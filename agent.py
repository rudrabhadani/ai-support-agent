"""Retrieval + answer logic for the support agent."""
import io
import re
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

import llm

CHUNK_WORDS = 70
MIN_SCORE = 0.08          # below this nothing relevant was found -> hand off to a human


@dataclass
class Chunk:
    source: str
    text: str


def read_file(name: str, data: bytes) -> str:
    if name.lower().endswith(".pdf"):
        return "\n".join(p.extract_text() or "" for p in PdfReader(io.BytesIO(data)).pages)
    return data.decode("utf-8", errors="ignore")


def split(source: str, text: str) -> list[Chunk]:
    """One chunk per markdown section; long sections are packed into ~CHUNK_WORDS pieces."""
    text = re.sub(r"(?m)^(#+ )", r"\n\1", text)      # start a new block at every heading
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    out, cur = [], []
    for p in paras:
        if cur and (p.startswith("#") or len(" ".join(cur).split()) + len(p.split()) > CHUNK_WORDS):
            out.append(Chunk(source, "\n".join(cur)))
            cur = []
        cur.append(p)
    if cur:
        out.append(Chunk(source, "\n".join(cur)))
    return out


class KnowledgeBase:
    def __init__(self, files: dict[str, bytes]):
        self.chunks = [c for name, data in files.items() for c in split(name, read_file(name, data))]
        self.vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
        self.matrix = self.vec.fit_transform([c.text for c in self.chunks])

    @classmethod
    def from_folder(cls, folder: str | Path):
        return cls({p.name: p.read_bytes() for p in sorted(Path(folder).iterdir())
                    if p.suffix.lower() in (".md", ".txt", ".pdf")})

    def search(self, query: str, k: int = 4) -> list[tuple[Chunk, float]]:
        scores = cosine_similarity(self.vec.transform([query]), self.matrix)[0]
        best = scores.argsort()[::-1][:k]
        return [(self.chunks[i], float(scores[i])) for i in best if scores[i] > 0]


SYSTEM = """You are the customer support assistant for {company}.
Answer ONLY from the numbered knowledge-base excerpts provided. Be friendly, short and specific.
Cite the excerpts you used by their numbers in `sources`.
If the excerpts do not contain the answer, or the customer is angry, asks for a refund decision,
or asks to speak to a person, set `escalate` to true and tell them a team member will follow up.
Never invent prices, policies or dates."""

SCHEMA = {
    "type": "object",
    "properties": {
        "answer": {"type": "string"},
        "sources": {"type": "array", "items": {"type": "integer"}},
        "escalate": {"type": "boolean"},
    },
    "required": ["answer", "sources", "escalate"],
    "additionalProperties": False,
}


def answer(question: str, kb: KnowledgeBase, history: list[dict], company: str) -> dict:
    hits = kb.search(question)
    if not hits or hits[0][1] < MIN_SCORE:
        return {"answer": "I couldn't find that in our help docs, so I've passed your question to our "
                          "team - someone will reply by email shortly.",
                "sources": [], "escalate": True, "mode": "rules"}

    if not llm.available():
        top = hits[0][0]
        text = re.sub(r"(?m)^#+\s*(.+)$", r"**\1**", top.text)   # headings -> bold
        return {"answer": text, "sources": [top.source], "escalate": False, "mode": "demo"}

    context = "\n\n".join(f"[{i}] ({c.source})\n{c.text}" for i, (c, _) in enumerate(hits, 1))
    convo = "\n".join(f"{m['role']}: {m['content']}" for m in history[-6:])
    prompt = f"Knowledge base excerpts:\n{context}\n\nRecent conversation:\n{convo}\n\nCustomer: {question}"
    out = llm.ask_json(SYSTEM.format(company=company), prompt, SCHEMA)
    out["sources"] = sorted({hits[i - 1][0].source for i in out["sources"] if 1 <= i <= len(hits)})
    out["mode"] = "ai"
    return out
