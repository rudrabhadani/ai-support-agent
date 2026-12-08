"""Streamlit UI: chat with a support agent grounded in your own documents."""
import csv
import datetime as dt
import os
from pathlib import Path

import streamlit as st

try:                                   # Streamlit Cloud secrets -> env
    os.environ.setdefault("ANTHROPIC_API_KEY", st.secrets.get("ANTHROPIC_API_KEY", ""))
except Exception:
    pass

import agent
import llm

HERE = Path(__file__).parent
TICKETS = HERE / "tickets.csv"

st.set_page_config(page_title="AI Support Agent", page_icon="💬", layout="wide")


@st.cache_resource
def sample_kb():
    return agent.KnowledgeBase.from_folder(HERE / "knowledge")


def log_ticket(question: str):
    new = not TICKETS.exists()
    with TICKETS.open("a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["time", "question"])
        w.writerow([dt.datetime.now().isoformat(timespec="seconds"), question])


with st.sidebar:
    st.header("Knowledge base")
    company = st.text_input("Company name", "Brewly Coffee Co.")
    uploads = st.file_uploader("Upload your own docs (PDF, TXT, MD)", accept_multiple_files=True,
                               type=["pdf", "txt", "md"])
    if uploads:
        kb = agent.KnowledgeBase({u.name: u.getvalue() for u in uploads})
        st.success(f"Using {len(uploads)} uploaded file(s) · {len(kb.chunks)} chunks")
    else:
        kb = sample_kb()
        st.info(f"Using the sample Brewly help center · {len(kb.chunks)} chunks")
    st.divider()
    if llm.available():
        st.success(f"AI mode · {llm.MODEL}")
    else:
        st.warning("Demo mode - set ANTHROPIC_API_KEY for AI answers. "
                   "Demo mode returns the best-matching help article.")
    if st.button("Clear chat"):
        st.session_state.messages = []
    if TICKETS.exists():
        st.caption("Escalated to a human")
        st.dataframe(list(csv.DictReader(TICKETS.open())), hide_index=True)

st.title("💬 AI Customer Support Agent")
st.caption("Answers from your documents, cites its sources, and hands off to a human when it isn't sure.")

if "messages" not in st.session_state:
    st.session_state.messages = []
    if st.query_params.get("q"):                 # ?q=... opens with a question asked
        st.session_state.pending = st.query_params["q"]

if not st.session_state.messages:
    cols = st.columns(3)
    for col, q in zip(cols, ["How do I pause my subscription?", "Do you ship to Canada?",
                             "Can I get a refund on a damaged bag?"]):
        if col.button(q, width="stretch"):
            st.session_state.pending = q

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("sources"):
            st.caption("Sources: " + ", ".join(m["sources"]))

question = st.chat_input("Ask a question…") or st.session_state.pop("pending", None)
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Searching the help center…"):
            try:
                res = agent.answer(question, kb, st.session_state.messages[:-1], company)
            except llm.LLMError as e:
                res = {"answer": f"⚠️ {e}", "sources": [], "escalate": False}
        st.markdown(res["answer"])
        if res["sources"]:
            st.caption("Sources: " + ", ".join(res["sources"]))
        if res["escalate"]:
            log_ticket(question)
            st.info("🙋 Handed off to a human agent - ticket created.")
    st.session_state.messages.append({"role": "assistant", "content": res["answer"],
                                      "sources": res["sources"]})
