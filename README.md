# simple-rag-qdrant

Ask questions about your own documents and get answers based only on what's in them.
Two small REST services:

```
index  POST /index   [{id, text, metadata}]  -> embedded (OpenAI) and stored in Qdrant
       POST /search  {"query", "limit"}      -> [{id, score, text, metadata}]
       GET  /info    model, dimension, tokenizer to chunk with
rag    POST /ask     {"question", "limit"}   -> {"answer", "sources"}
       GET  /info
```

`rag` only calls `index /search` and the LLM. Only `index` knows about Qdrant and the embedding model.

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
