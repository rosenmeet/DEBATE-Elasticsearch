#!/usr/bin/env python3
"""
Filter arguments_nested_raw.json to only the ~121 delta-earning arguments.

Walks the Zenodo DeltaBot tree (same logic as fix_delta_signals.py) to find
Reddit comment IDs that earned a delta but are NOT already in arguments_enriched.json.
Then keeps only those entries from arguments_nested_raw.json.

Run: python filter_nested_delta.py
Output: arguments_nested_delta_only.json  (~121 args instead of 17,854)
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
MAX_THREADS   = 500
ENRICHED_FILE = "arguments_enriched.json"
NESTED_RAW    = "arguments_nested_raw.json"
OUTPUT        = "arguments_nested_delta_only.json"


def walk_tree(comment):
    yield comment
    for child in comment.get("children", []):
        yield from walk_tree(child)


def find_delta_ids(top_level_comments, op_author):
    all_by_id = {}
    for top in top_level_comments:
        for c in walk_tree(top):
            cid = c.get("id")
            if cid:
                all_by_id[cid] = c

    delta_ids = set()
    for c in all_by_id.values():
        body   = c.get("body", "")
        author = c.get("author", "")

        if author == "DeltaBot" and "Confirmed" in body:
            op_raw  = c.get("parent_id", "").replace("t1_", "")
            if op_raw in all_by_id:
                arg_raw = all_by_id[op_raw].get("parent_id", "").replace("t1_", "")
                if arg_raw in all_by_id:
                    delta_ids.add(arg_raw)

        if author == op_author and (
            "!delta" in body.lower() or "Δ" in body or "&#916;" in body
        ):
            arg_raw = c.get("parent_id", "").replace("t1_", "")
            if arg_raw in all_by_id:
                delta_ids.add(arg_raw)

    return delta_ids


def main():
    log.info("Loading existing dataset: %s", ENRICHED_FILE)
    with open(ENRICHED_FILE, encoding="utf-8") as f:
        existing = json.load(f)
    existing_bodies = {a.get("argument", "").strip()[:300] for a in existing}
    log.info("Existing dataset: %d arguments", len(existing_bodies))

    missing_delta_reddit_ids = set()
    thread_count = 0

    log.info("Streaming Zenodo to find missing delta Reddit IDs...")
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
                comments  = thread.get("comments", [])
                delta_ids = find_delta_ids(comments, op_author)

                if delta_ids:
                    all_by_id = {}
                    for top in comments:
                        for c in walk_tree(top):
                            cid = c.get("id")
                            if cid:
                                all_by_id[cid] = c

                    for raw_id in delta_ids:
                        comment = all_by_id.get(raw_id)
                        if not comment:
                            continue
                        body_key = comment.get("body", "").strip()[:300]
                        if body_key not in existing_bodies:
                            missing_delta_reddit_ids.add(raw_id)

                thread_count += 1
                if thread_count % 100 == 0:
                    log.info("  %d/%d threads | missing delta IDs so far: %d",
                             thread_count, MAX_THREADS, len(missing_delta_reddit_ids))
                if thread_count >= MAX_THREADS:
                    break

            if thread_count >= MAX_THREADS:
                break

    log.info("Missing delta Reddit IDs: %d", len(missing_delta_reddit_ids))

    log.info("Loading %s ...", NESTED_RAW)
    with open(NESTED_RAW, encoding="utf-8") as f:
        nested = json.load(f)
    log.info("Total nested args: %d", len(nested))

    filtered = []
    for arg in nested:
        arg_id = arg.get("id", "")
        if arg_id.startswith("cmv_n"):
            reddit_id = arg_id[5:]          # strip "cmv_n" prefix
            if reddit_id in missing_delta_reddit_ids:
                filtered.append(arg)

    log.info("Filtered to %d delta-only nested args", len(filtered))

    with open(OUTPUT, "w", encoding="utf-8") as f:
        json.dump(filtered, f, indent=2)
    log.info("Saved -> %s", OUTPUT)
    log.info("")
    log.info("Next step:")
    log.info("  enrich_with_llm.py --input %s --output arguments_nested_enriched.json", OUTPUT)


if __name__ == "__main__":
    main()
