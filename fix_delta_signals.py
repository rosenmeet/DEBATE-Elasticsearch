#!/usr/bin/env python3
"""
Patch quality_signal in arguments_enriched.json using proper DeltaBot detection.

Instead of relying on a 'delta' field (which is absent in the Zenodo data),
this script walks the comment children tree of each thread to find the
DeltaBot confirmation chain:

  depth 0: the argument that changed OP's mind   <- flagged quality_signal=True
  depth 1: OP replies "!delta" or awards Δ
  depth 2: DeltaBot: "Confirmed: 1 delta awarded..."

Run: python fix_delta_signals.py
"""

import bz2
import json
import logging
import requests
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

URL = "https://zenodo.org/records/3778298/files/threads.jsonl.bz2?download=1"
MAX_THREADS = 500
ENRICHED_FILE = "arguments_enriched.json"


def walk_tree(comment):
    """Yield every comment in the subtree rooted at comment (DFS)."""
    yield comment
    for child in comment.get("children", []):
        yield from walk_tree(child)


def find_delta_ids(top_level_comments, op_author):
    """
    Return the set of raw Reddit comment IDs that earned a delta in this thread.

    Two signals are used:
      1. DeltaBot confirms a delta  -> grandparent of DeltaBot = the argument
      2. OP writes !delta / Δ       -> parent of that comment = the argument
    """
    all_by_id = {}
    for top in top_level_comments:
        for c in walk_tree(top):
            cid = c.get("id")
            if cid:
                all_by_id[cid] = c

    delta_ids = set()

    for c in all_by_id.values():
        body = c.get("body", "")
        author = c.get("author", "")

        # Signal 1: DeltaBot
        if author == "DeltaBot" and "Confirmed" in body:
            op_delta_raw = c.get("parent_id", "").replace("t1_", "")
            if op_delta_raw in all_by_id:
                arg_raw = all_by_id[op_delta_raw].get("parent_id", "").replace("t1_", "")
                if arg_raw in all_by_id:
                    delta_ids.add(arg_raw)

        # Signal 2: OP's own !delta or Δ award (backup)
        if author == op_author and (
            "!delta" in body.lower()
            or "Δ" in body
            or "&#916;" in body
        ):
            arg_raw = c.get("parent_id", "").replace("t1_", "")
            if arg_raw in all_by_id:
                delta_ids.add(arg_raw)

    return delta_ids


def main():
    log.info("Loading %s ...", ENRICHED_FILE)
    with open(ENRICHED_FILE, encoding="utf-8") as f:
        args = json.load(f)
    log.info("Loaded %d arguments", len(args))

    id_to_idx = {a["id"]: i for i, a in enumerate(args)}
    prev_delta_count = sum(1 for a in args if a.get("quality_signal"))
    log.info("Current quality_signal=True count: %d (vote-based)", prev_delta_count)

    delta_cmv_ids = set()
    thread_count = 0

    log.info("Streaming Zenodo dataset (up to %d threads)...", MAX_THREADS)
    with requests.get(URL, stream=True, timeout=300) as r:
        r.raise_for_status()
        decompressor = bz2.BZ2Decompressor()
        buffer = b""

        for chunk in r.iter_content(chunk_size=16384):
            if not chunk:
                continue
            try:
                buffer += decompressor.decompress(chunk)
            except Exception:
                break

            while b"\n" in buffer:
                line, buffer = buffer.split(b"\n", 1)
                if not line.strip():
                    continue
                try:
                    thread = json.loads(line.decode("utf-8"))
                except json.JSONDecodeError:
                    continue

                op_author = thread.get("author", "")
                comments = thread.get("comments", [])
                delta_reddit_ids = find_delta_ids(comments, op_author)

                for idx, comment in enumerate(comments):
                    raw_id = comment.get("id", "")
                    if raw_id in delta_reddit_ids:
                        cmv_id = f"cmv_{thread_count}_{idx}"
                        if cmv_id in id_to_idx:
                            delta_cmv_ids.add(cmv_id)

                thread_count += 1
                if thread_count % 100 == 0:
                    log.info(
                        "  %d/%d threads processed, %d delta args found so far",
                        thread_count, MAX_THREADS, len(delta_cmv_ids),
                    )
                if thread_count >= MAX_THREADS:
                    break

            if thread_count >= MAX_THREADS:
                break

    log.info(
        "Streaming done. %d threads scanned, %d delta-worthy arguments found.",
        thread_count, len(delta_cmv_ids),
    )

    # Patch quality_signal
    for arg in args:
        arg["quality_signal"] = arg["id"] in delta_cmv_ids

    new_delta_count = sum(1 for a in args if a.get("quality_signal"))
    log.info(
        "quality_signal before: %d  |  after: %d  |  change: %+d",
        prev_delta_count, new_delta_count, new_delta_count - prev_delta_count,
    )

    tmp = ENRICHED_FILE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(args, f, indent=2)
    Path(tmp).replace(ENRICHED_FILE)
    log.info("Saved patched data -> %s", ENRICHED_FILE)


if __name__ == "__main__":
    main()
