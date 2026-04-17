from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from rag.index import rebuild_index


def main() -> None:
    stats = rebuild_index()
    print(f"Indexed sources={stats.sources} items={stats.items} chunks={stats.chunks}")


if __name__ == "__main__":
    main()

