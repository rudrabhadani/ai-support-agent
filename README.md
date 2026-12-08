# AI Customer Support Agent (RAG)

**A support chatbot that answers from your own help docs, cites its sources, and hands off to a human when it isn't sure.**

Most support tickets ask questions that are already answered somewhere in your docs. This agent answers them instantly, around the clock, without inventing policies.

![screenshot](screenshot.png)

## What it does
- **Grounded answers:** retrieves the most relevant sections of your PDFs, Markdown or text files, and Claude answers *only* from them.
- **Source citations:** every answer shows which document it came from.
- **Human handoff:** when the answer isn't in the docs, or the customer is upset or asks for a person, it creates a ticket (`tickets.csv`) instead of guessing.
- **Bring your own docs:** upload files in the sidebar and the knowledge base rebuilds instantly.
- **Demo mode:** with no API key, it runs retrieval only and returns the best-matching help article, so anyone can try it for free.

## How it works
```
question → TF-IDF search over doc sections → top 4 excerpts → Claude (structured JSON:
answer, cited sources, escalate flag) → reply  |  escalate → ticket for a human
```

## Run locally
```bash
pip install -r requirements.txt
export ANTHROPIC_API_KEY=sk-ant-...      # optional - leave unset for demo mode
streamlit run app.py
```
Open with a question already asked: `http://localhost:8501/?q=Do you ship to Canada?`

## Deploy free
Push to GitHub, then create an app on [Streamlit Community Cloud](https://share.streamlit.io) pointing at `app.py`. Add `ANTHROPIC_API_KEY` under **Settings → Secrets**.

## Adapting it for a business
- Replace `knowledge/` with the client's help center, policies or product sheets.
- Edit the `SYSTEM` prompt in `agent.py` for tone and escalation rules.
- Swap `tickets.csv` for a helpdesk API (Zendesk, Freshdesk, HubSpot) or an email or Slack alert.
- Embed on a website through an iframe, or expose `agent.answer()` behind an API.

## Tech
Python · Claude API (structured outputs) · scikit-learn TF-IDF retrieval · pypdf · Streamlit

*Sample data: "Brewly Coffee Co." is a fictional company.*
