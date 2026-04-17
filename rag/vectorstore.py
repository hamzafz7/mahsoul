from __future__ import annotations

import chromadb
from chromadb.config import Settings as ChromaSettings


def get_chroma_client(persist_dir: str) -> chromadb.PersistentClient:
    return chromadb.PersistentClient(
        path=persist_dir,
        settings=ChromaSettings(anonymized_telemetry=False),
    )

