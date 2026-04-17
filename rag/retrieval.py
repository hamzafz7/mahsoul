from __future__ import annotations

from dataclasses import dataclass

from .embeddings import embed_texts, get_openai_client
from .settings import settings
from .vectorstore import get_chroma_client


@dataclass(frozen=True)
class Retrieved:
    id: str
    text: str
    metadata: dict
    score: float | None


def retrieve(query: str, *, k: int = 5) -> list[Retrieved]:
    chroma = get_chroma_client(settings.rag_persist_dir)
    col = chroma.get_collection(settings.rag_collection)

    client = get_openai_client(settings.openai_api_key)
    q_emb = embed_texts(client, [query])[0]
    res = col.query(query_embeddings=[q_emb], n_results=k, include=["documents", "metadatas", "distances"])

    ids = (res.get("ids") or [[]])[0]
    docs = (res.get("documents") or [[]])[0]
    metas = (res.get("metadatas") or [[]])[0]
    dists = (res.get("distances") or [[]])[0]

    out: list[Retrieved] = []
    for i in range(len(ids)):
        out.append(Retrieved(id=ids[i], text=docs[i], metadata=metas[i], score=dists[i] if i < len(dists) else None))
    return out

