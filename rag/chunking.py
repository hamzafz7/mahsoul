from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Chunk:
    id: str
    text: str
    metadata: dict


def simple_chunk_text(text: str, *, max_chars: int = 1200, overlap: int = 150) -> list[str]:
    t = " ".join((text or "").split())
    if not t:
        return []
    if len(t) <= max_chars:
        return [t]

    chunks: list[str] = []
    start = 0
    while start < len(t):
        end = min(len(t), start + max_chars)
        chunk = t[start:end]
        chunks.append(chunk)
        if end >= len(t):
            break
        start = max(0, end - overlap)
    return chunks

