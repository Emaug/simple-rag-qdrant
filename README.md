# simple-rag-qdrant

Ask questions about your own documents and get answers based only on what's in them.
Two small REST services:

```
index  POST /index   [{id, text, metadata}]                  -> embedded and stored in Qdrant
       POST /search  {"query", "limit", "mode", "filter"}    -> [{id, score, text, metadata}]
       GET  /info    model, dimension, tokenizer to chunk with
rag    POST /ask     {"question", "limit", "mode", "filter"} -> {"answer", "sources"}
       GET  /info
```

`rag` only calls `index /search` and the LLM. Only `index` knows about Qdrant and the embedding model.

## Search

Each chunk is stored with two vectors:

- `dense`: OpenAI embedding. Finds text with the same meaning, even with other words.
- `bm25`: keyword vector. Finds the exact words, such as names, symbols and terms.

`mode` picks how to search:

| mode | uses | good for |
|---|---|---|
| `hybrid` (default) | both, merged with RRF | most questions |
| `dense` | meaning only | questions phrased differently from the text |
| `keyword` | words only | exact terms, e.g. "W-entropy" |

`filter` narrows the search to chunks whose metadata matches:

```json
{"question": "What is the entropy formula?",
 "filter": {"dokument": "paper.pdf", "har_formel": true, "sidor": {"gte": 10, "lte": 12}}}
```

- a value must match exactly: `"har_formel": true`
- a list matches any of them: `"dokument": ["a.pdf", "b.pdf"]`
- a range uses `gte`, `gt`, `lte`, `lt`: `"sidor": {"gte": 10}`. For a list like `sidor`, one page in range is enough.

A collection created before hybrid search has no `bm25` vector. Delete it and index again.

## Input to /index

Chunks come from a chunking service, e.g. [docling-qdrant-rag](https://github.com/Emaug/docling-qdrant-rag):

```json
{
  "chunks": [
    {
      "id": "paper.pdf#12",
      "text": "Heading\nText to embed ...",
      "metadata": {"dokument": "paper.pdf", "sidor": [4]}
    }
  ]
}
```

- `id` must be stable. The same id overwrites the same point.
- If `metadata.dokument` is set, that document's old chunks are removed before the new ones are stored.
- `metadata` can hold anything. It is returned with each search hit.

## Run

1. Copy `.env.example` to `.env` and add your `OPENAI_API_KEY`.
2. `docker compose up --build`
3. Send chunks to http://localhost:8001/index.
4. Ask questions at http://localhost:8002/docs (`POST /ask`).
