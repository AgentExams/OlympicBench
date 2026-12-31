"""Copy the featured and median replays from full runs into the website's replay directory.

Recording all eval seeds for every agent produces more data than the site needs. This
copies the `featured` entry (best valid seed, else the lowest seed) and the explicitly
marked `median` entry per (event, agent), then rebuilds `<to>/index.json` from every
`.olyr` under `--to` while preserving the full-run median markers.

    python scripts/publish_replays.py \
        --from /path/replays_all --from /path/replays_ref --to web/public/replays
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import record_replays


def published_entries(src: Path) -> list[dict]:
    index = json.loads((src / "index.json").read_text(encoding="utf-8"))
    return [e for e in index["entries"] if e.get("featured") or e.get("median")]


def publish(sources: list[Path], dest: Path) -> tuple[int, int]:
    copied = 0
    median_paths = set()
    for src in sources:
        for entry in published_entries(src):
            target = dest / entry["path"]
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src / entry["path"], target)
            copied += 1
            if entry.get("median"):
                median_paths.add(entry["path"])
    index = record_replays.build_index(dest)
    for entry in index["entries"]:
        entry["median"] = entry["path"] in median_paths
    (dest / record_replays.INDEX_NAME).write_text(json.dumps(index, indent=1) + "\n", encoding="utf-8")
    return copied, len(index["entries"])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--from", dest="sources", action="append", required=True, type=Path)
    ap.add_argument("--to", dest="dest", required=True, type=Path)
    args = ap.parse_args(argv)
    copied, total = publish(args.sources, args.dest)
    print(f"copied {copied} featured/median replay(s); {args.dest}/index.json now lists {total}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
