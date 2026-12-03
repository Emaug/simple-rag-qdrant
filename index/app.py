"""index: embeds chunks with OpenAI, stores them in Qdrant and searches them.

The only service that knows about the embedding model and Qdrant.
"""

import os
import uuid

import requests
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
QDRANT_URL = os.getenv("QDRANT_URL", "http://qdrant:6333")
COLLECTION = os.getenv("COLLECTION", "documents")
MODEL = "text-embedding-3-small"   # 1536 dimensions
BATCH = 100                        # texts per OpenAI call / points per Qdrant call

app = FastAPI(title="index")


class Chunk(BaseModel):
    id: str                        # stable, e.g. "paper.pdf#12"
    text: str                      # what gets embedded
    metadata: dict = {}            # stored next to the vector, e.g. {"dokument": "paper.pdf"}


class IndexIn(BaseModel):
    chunks: list[Chunk] = Field(min_length=1)


class SearchIn(BaseModel):
    query: str
    limit: int = 5


def embed(texts):
    """Texts -> vectors, same order."""
    if not OPENAI_API_KEY:
        raise HTTPException(500, "OPENAI_API_KEY is missing in .env")
    vectors = []
    for i in range(0, len(texts), BATCH):
        r = requests.post(
            "https://api.openai.com/v1/embeddings",
            headers={"Authorization": f"Bearer {OPENAI_API_KEY}"},
            json={"model": MODEL, "input": texts[i:i + BATCH]},
            timeout=120,
        )
        if not r.ok:
            raise HTTPException(r.status_code, r.text)
        vectors += [d["embedding"] for d in sorted(r.json()["data"], key=lambda d: d["index"])]
    return vectors


def qdrant(method, path, body=None):
    """Call Qdrant's REST API."""
    r = requests.request(method, f"{QDRANT_URL}{path}", json=body, timeout=60)
    r.raise_for_status()
    return r.json()


def create_collection(dimension):
    """Create the collection once, with indexes on the fields we filter on."""
    r = requests.get(f"{QDRANT_URL}/collections/{COLLECTION}", timeout=60)
    if r.ok:
        size = r.json()["result"]["config"]["params"]["vectors"]["dense"]["size"]
        if size != dimension:
            raise HTTPException(400, f"'{COLLECTION}' has dimension {size}, vectors have {dimension}.")
        return
    qdrant("PUT", f"/collections/{COLLECTION}", {"vectors": {"dense": {"size": dimension, "distance": "Cosine"}}})
    for field, schema in [("dokument", "keyword"), ("text", "text")]:
        qdrant("PUT", f"/collections/{COLLECTION}/index", {"field_name": field, "field_schema": schema})


@app.get("/info")
def info():
    """What the other services need to know, e.g. which tokenizer to chunk with."""
    return {
        "service": "index",
        "model": MODEL,
        "dimension": 1536,
        "tokenizer": "cl100k_base",
        "hf_tokenizer": "Xenova/text-embedding-ada-002",   # same tokenizer, for Docling
        "max_tokens": 8191,
        "collection": COLLECTION,
    }


@app.post("/index")
def index(body: IndexIn):
    """[{id, text, metadata}] -> embedded and stored. Old chunks of the same document are replaced."""
    vectors = embed([c.text for c in body.chunks])
    create_collection(len(vectors[0]))

    # Remove the document's old chunks, so none are left if the count went down
    for doc in {c.metadata["dokument"] for c in body.chunks if "dokument" in c.metadata}:
        qdrant("POST", f"/collections/{COLLECTION}/points/delete?wait=true",
               {"filter": {"must": [{"key": "dokument", "match": {"value": doc}}]}})

    points = [{
        "id": str(uuid.uuid5(uuid.NAMESPACE_URL, c.id)),
        "vector": {"dense": v},
        "payload": {**c.metadata, "chunk_id": c.id, "text": c.text},
    } for c, v in zip(body.chunks, vectors)]
    for i in range(0, len(points), BATCH):
        qdrant("PUT", f"/collections/{COLLECTION}/points?wait=true", {"points": points[i:i + BATCH]})
    return {"count": len(points), "collection": COLLECTION}


@app.post("/search")
def search(body: SearchIn):
    """{"query"} -> the closest chunks: [{id, score, text, metadata}]."""
    vector = embed([body.query])[0]
    res = qdrant("POST", f"/collections/{COLLECTION}/points/query",
                 {"query": vector, "using": "dense", "limit": body.limit, "with_payload": True})
    hits = []
    for p in res["result"]["points"]:
        payload = p["payload"]
        hits.append({
            "id": payload.pop("chunk_id"),
            "score": p["score"],
            "text": payload.pop("text"),
            "metadata": payload,
        })
    return {"hits": hits}
