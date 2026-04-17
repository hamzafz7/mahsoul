from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class KnowledgeItem:
    crop: str
    type: str
    title: str
    content: str
    keywords: list[str]
    source_path: str
    idx_in_source: int

    def to_text(self) -> str:
        kw = ", ".join(self.keywords or [])
        return (
            f"crop: {self.crop}\n"
            f"type: {self.type}\n"
            f"title: {self.title}\n"
            f"keywords: {kw}\n\n"
            f"{self.content}".strip()
        )

    def to_metadata(self) -> dict[str, Any]:
        return {
            "crop": self.crop,
            "type": self.type,
            "title": self.title,
            "source_path": self.source_path,
            "idx_in_source": self.idx_in_source,
            "keywords": ",".join(self.keywords or []),
        }


def load_knowledge_items(path: str) -> list[KnowledgeItem]:
    p = Path(path)
    data = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"Expected a list in {path}, got {type(data).__name__}")

    items: list[KnowledgeItem] = []
    for i, row in enumerate(data):
        if not isinstance(row, dict):
            continue
        items.append(
            KnowledgeItem(
                crop=str(row.get("crop", "")).strip(),
                type=str(row.get("type", "")).strip(),
                title=str(row.get("title", "")).strip(),
                content=str(row.get("content", "")).strip(),
                keywords=[str(x).strip() for x in (row.get("keywords") or []) if str(x).strip()],
                source_path=str(p),
                idx_in_source=i,
            )
        )
    return items


def parse_sources_list(sources: str) -> list[str]:
    # Accept ';' (Windows-friendly) and ','.
    parts = [x.strip() for x in sources.replace(",", ";").split(";")]
    return [p for p in parts if p]
