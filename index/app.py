"""index: embeds chunks with OpenAI, stores them in Qdrant and searches them.

The only service that knows about the embedding model and Qdrant.
Each chunk gets two vectors:
  dense  OpenAI embedding, finds text with the same meaning
  bm25   keyword vector, finds the exact words (names, symbols, terms)
"""

import os
import re
import uuid
import zlib
from collections import Counter
from typing import Literal

import requests
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
QDRANT_URL = os.getenv("QDRANT_URL", "http://qdrant:6333")
COLLECTION = os.getenv("COLLECTION", "documents")
MODEL = "text-embedding-3-small"   # 1536 dimensions
BATCH = 100                        # texts per OpenAI call / points per Qdrant call

# BM25: k1 = how fast repeated words stop counting, b = how much long chunks are penalized
K1, B, AVG_LEN = 1.2, 0.75, 256
STOPWORDS = set("""a an and are as at be by for from has have in is it its of on or that the
this to was were which with we our us not but can if then than so such these those there""".split())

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
    mode: Literal["hybrid", "dense", "keyword"] = "hybrid"
    filter: dict = {}              # e.g. {"har_formel": true, "sidor": {"gte": 10, "lte": 12}}


def embed(texts):
    """Texts -> dense vectors, same order."""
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


def words(text):
    """'The Ricci flow, Ricci!' -> ['ricci', 'flow', 'ricci']"""
    return [w for w in re.findall(r"\w+", text.lower()) if w not in STOPWORDS]


def bm25(text, query=False):
    """Text -> sparse vector {indices, values}. Each word gets a fixed number (its hash).

    Documents: word weight grows with how often it appears, but levels off (K1),
    and long chunks count a bit less (B). Queries: every word weighs 1.
    Qdrant adds the IDF part itself (rare words count more), see "modifier": "idf".
    """
    counts = Counter(words(text))
    weights = {}
    for word, tf in counts.items():
        if query:
            w = 1.0
        else:
            w = tf * (K1 + 1) / (tf + K1 * (1 - B + B * sum(counts.values()) / AVG_LEN))
        i = zlib.crc32(word.encode())
        weights[i] = weights.get(i, 0) + w     # two words with the same hash: add them
    return {"indices": list(weights), "values": list(weights.values())}


def to_filter(f):
    """{"field": value} -> Qdrant filter. Value can be a value, a list (any of) or a range."""
    must = []
    for key, value in f.items():
        if isinstance(value, dict):
            must.append({"key": key, "range": value})               # {"gte": 10, "lte": 12}
        elif isinstance(value, list):
            must.append({"key": key, "match": {"any": value}})      # ["a.pdf", "b.pdf"]
        else:
            must.append({"key": key, "match": {"value": value}})    # true, "a.pdf", 4
    return {"must": must} if must else None


def qdrant(method, path, body=None):
    """Call Qdrant's REST API."""
    r = requests.request(method, f"{QDRANT_URL}{path}", json=body, timeout=60)
    if not r.ok:
        raise HTTPException(r.status_code, f"Qdrant: {r.text}")
    return r.json()


def create_collection(dimension):
    """Create the collection once, with indexes on the fields we filter on."""
    r = requests.get(f"{QDRANT_URL}/collections/{COLLECTION}", timeout=60)
    if r.ok:
        params = r.json()["result"]["config"]["params"]
        size = params["vectors"]["dense"]["size"]
        if size != dimension:
            raise HTTPException(400, f"'{COLLECTION}' has dimension {size}, vectors have {dimension}.")
        if "bm25" not in (params.get("sparse_vectors") or {}):
            raise HTTPException(400, f"'{COLLECTION}' was created without bm25 (before hybrid search). "
                                     f"Delete it: DELETE {QDRANT_URL}/collections/{COLLECTION}, then index again.")
        return
    qdrant("PUT", f"/collections/{COLLECTION}", {
        "vectors": {"dense": {"size": dimension, "distance": "Cosine"}},
        "sparse_vectors": {"bm25": {"modifier": "idf"}},
    })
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
        "search_modes": ["hybrid", "dense", "keyword"],
        "filter_example": {"dokument": "paper.pdf", "har_formel": True, "sidor": {"gte": 10, "lte": 12}},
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
        "vector": {"dense": v, "bm25": bm25(c.text)},
        "payload": {**c.metadata, "chunk_id": c.id, "text": c.text},
    } for c, v in zip(body.chunks, vectors)]
    for i in range(0, len(points), BATCH):
        qdrant("PUT", f"/collections/{COLLECTION}/points?wait=true", {"points": points[i:i + BATCH]})
    return {"count": len(points), "collection": COLLECTION}


@app.post("/search")
def search(body: SearchIn):
    """{"query", "limit", "mode", "filter"} -> the closest chunks: [{id, score, text, metadata}]."""
    flt = to_filter(body.filter)
    f = {"filter": flt} if flt else {}   # leave out when empty
    sparse = bm25(body.query, query=True)
    mode = body.mode
    if mode != "dense" and not sparse["indices"]:
        mode = "dense"             # only stopwords in the query: nothing to match on

    if mode == "dense":
        q = {"query": embed([body.query])[0], "using": "dense"}
    elif mode == "keyword":
        q = {"query": sparse, "using": "bm25"}
    else:  # hybrid: fetch candidates both ways, then merge the two rankings (RRF)
        q = {
            "prefetch": [
                {"query": embed([body.query])[0], "using": "dense", "limit": body.limit * 4, **f},
                {"query": sparse, "using": "bm25", "limit": body.limit * 4, **f},
            ],
            "query": {"fusion": "rrf"},
        }

    res = qdrant("POST", f"/collections/{COLLECTION}/points/query",
                 {**q, **f, "limit": body.limit, "with_payload": True})
    hits = []
    for p in res["result"]["points"]:
        payload = p["payload"]
        hits.append({
            "id": payload.pop("chunk_id"),
            "score": p["score"],
            "text": payload.pop("text"),
            "metadata": payload,
        })
    return {"mode": mode, "hits": hits}
