"""rag: answers a question from the chunks the index service finds.

Knows nothing about Qdrant or embeddings, only calls index /search and an LLM.
"""

import os
from typing import Literal

import requests
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
INDEX_URL = os.getenv("INDEX_URL", "http://index:8000")

SYSTEM_PROMPT = (
    "You answer questions based on the document excerpts you are given. "
    "Only use information found in the excerpts. "
    "If the answer is not there, say that you don't know. "
    "State which document and page the answer comes from."
)

app = FastAPI(title="rag")


class AskIn(BaseModel):
    question: str
    limit: int = 5                 # how many chunks to give the LLM
    mode: Literal["hybrid", "dense", "keyword"] = "hybrid"
    filter: dict = {}              # passed on to index /search, e.g. {"har_formel": true}


def source(hit):
    """Short label for a chunk, e.g. 'paper.pdf, p. 4'."""
    m = hit["metadata"]
    pages = ", ".join(str(p) for p in m.get("sidor", []))
    return f"{m.get('dokument', hit['id'])}" + (f", p. {pages}" if pages else "")


@app.get("/info")
def info():
    return {"service": "rag", "model": MODEL, "index": INDEX_URL}


@app.post("/ask")
def ask(body: AskIn):
    """{"question", "limit", "mode", "filter"} -> {"answer", "sources"}."""
    if not OPENAI_API_KEY:
        raise HTTPException(500, "OPENAI_API_KEY is missing in .env")

    r = requests.post(f"{INDEX_URL}/search", timeout=60, json={
        "query": body.question, "limit": body.limit, "mode": body.mode, "filter": body.filter})
    if not r.ok:
        raise HTTPException(r.status_code, r.text)   # e.g. a bad filter: show index's message
    hits = r.json()["hits"]
    if not hits:
        return {"answer": "No document excerpts match the filter.", "sources": []}

    context = "\n\n---\n\n".join(f"[{source(h)}]\n{h['text']}" for h in hits)
    r = requests.post(
        "https://api.openai.com/v1/chat/completions",
        headers={"Authorization": f"Bearer {OPENAI_API_KEY}"},
        json={
            "model": MODEL,
            "max_tokens": 500,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"Document excerpts:\n{context}\n\nQuestion: {body.question}"},
            ],
        },
        timeout=120,
    )
    if not r.ok:
        raise HTTPException(r.status_code, r.text)

    return {
        "answer": r.json()["choices"][0]["message"]["content"],
        "sources": [{"id": h["id"], "source": source(h), "score": round(h["score"], 3)} for h in hits],
    }
