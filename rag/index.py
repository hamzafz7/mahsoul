from __future__ import annotations

from dataclasses import dataclass

from .chunking import Chunk, simple_chunk_text
from .embeddings import embed_texts, get_openai_client
from .io import KnowledgeItem, load_knowledge_items, parse_sources_list
from .settings import settings
from .vectorstore import get_chroma_client


@dataclass(frozen=True)
class IndexStats:
    sources: int
    items: int
    chunks: int


def build_chunks(items: list[KnowledgeItem]) -> list[Chunk]:
    chunks: list[Chunk] = []
    for it in items:
        base_meta = it.to_metadata()
        for j, part in enumerate(simple_chunk_text(it.to_text())):
            cid = f"{it.source_path}::item{it.idx_in_source}::chunk{j}"
            meta = dict(base_meta)
            meta["chunk_idx"] = j
            chunks.append(Chunk(id=cid, text=part, metadata=meta))
    return chunks


def rebuild_index(*, sources: str | None = None) -> IndexStats:
    srcs = parse_sources_list(sources or settings.rag_sources)
    all_items: list[KnowledgeItem] = []
    for s in srcs:
        all_items.extend(load_knowledge_items(s))

    chunks = build_chunks(all_items)

    chroma = get_chroma_client(settings.rag_persist_dir)
    # Recreate collection (simple + deterministic).
    try:
        chroma.delete_collection(settings.rag_collection)
    except Exception:
        pass
    col = chroma.get_or_create_collection(name=settings.rag_collection, metadata={"hnsw:space": "cosine"})

    client = get_openai_client(settings.openai_api_key)
    batch_size = 96
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i : i + batch_size]
        embs = embed_texts(client, [c.text for c in batch])
        col.add(
            ids=[c.id for c in batch],
            documents=[c.text for c in batch],
            metadatas=[c.metadata for c in batch],
            embeddings=embs,
        )

    return IndexStats(sources=len(srcs), items=len(all_items), chunks=len(chunks))

