#!/usr/bin/env python3
"""
Incrementally extract nested (depth >= 1) CMV comments missing from the existing dataset.

prepare_data.py originally only extracted top-level (depth 0) replies to the OP.
This meant 121 delta-earning arguments — which live deeper in the discussion tree —
were never added to the index. This script finds exactly those missing comments
without requiring a full re-run of the pipeline.

Workflow:
  1. python extract_nested_args.py         -> arguments_nested_raw.json
  2. python enrich_with_llm.py \\
         --input  arguments_nested_raw.json \\
         --output arguments_nested_enriched.json
  3. python merge_nested_args.py
  4. python fix_delta_signals.py
  5. python generate_embeddings.py
  6. python index_data.py
"""

import bz2
import json
import logging
import re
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
OUTPUT = "arguments_nested_raw.json"

SKIP_PHRASES = [
    "Submission Rule",
    "has been removed",
    "your submission has been",
    "[deleted]",
    "[removed]",
    "u/DeltaBot",
    "Confirmed: 1 delta",
    "Hello, users of CMV!",
]


def is_quality_argument(text):
    if len(text.strip()) < 50:
        return False
    text_lower = text.lower()
    for phrase in SKIP_PHRASES:
        if phrase.lower() in text_lower:
            return False
    if text.count("http") > 2:
        return False
    return True


def extract_claim(text):
    text = re.sub(r'\*+', '', text)
    text = re.sub(r'&gt;.*?\n', '', text)
    text = re.sub(r'\n+', ' ', text).strip()
    sentences = re.split(r'(?<=[.!?])\s+', text)
    if not sentences:
        return text[:200]
    claim = sentences[0]
    if len(claim) < 50 and len(sentences) > 1:
        claim = f"{claim} {sentences[1]}"
    return claim[:300]


def walk_tree(comment, depth=0):
    """Yield (comment, depth) for every node in the subtree."""
    yield comment, depth
    for child in comment.get("children", []):
        yield from walk_tree(child, depth + 1)


def main():
    log.info("Loading existing dataset: %s", ENRICHED_FILE)
    with open(ENRICHED_FILE, encoding="utf-8") as f:
        existing = json.load(f)

    # Index by first 300 chars of body text — same key used by fix_delta_signals.py
    existing_bodies = {a.get("argument", "").strip()[:300] for a in existing}
    log.info("Existing dataset: %d arguments", len(existing_bodies))

    nested_args = []
    thread_count = 0
    skipped_quality = 0
    skipped_duplicate = 0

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

                topic = thread.get("title", "unknown")
                top_level_comments = thread.get("comments", [])

                for top_comment in top_level_comments:
                    for comment, depth in walk_tree(top_comment):
                        if depth == 0:
                            continue  # Already in existing dataset

                        body = comment.get("body", "").strip()
                        body_key = body[:300]

                        if body_key in existing_bodies:
                            skipped_duplicate += 1
                            continue

                        if not is_quality_argument(body):
                            skipped_quality += 1
                            continue

                        reddit_id = comment.get("id", "")
                        arg_id = f"cmv_n{reddit_id}" if reddit_id else f"cmv_nested_{thread_count}_{len(nested_args)}"

                        nested_args.append({
                            "topic": topic,
                            "id": arg_id,
                            "responds_to": comment.get("parent_id"),
                            "depth": depth,
                            "claim": extract_claim(body),
                            "premises": [],
                            "argument": body[:2000],
                            "stance": "nuanced",  # LLM enrichment will correct this
                            "quality_signal": False,  # fix_delta_signals.py will set this
                            "votes_normalized": float(comment.get("score", 0)) / 100.0,
                        })
                        existing_bodies.add(body_key)  # prevent duplicates within this run

                thread_count += 1
                if thread_count % 100 == 0:
                    log.info(
                        "  %d/%d threads | %d new nested args found",
                        thread_count, MAX_THREADS, len(nested_args),
                    )
                if thread_count >= MAX_THREADS:
                    break

            if thread_count >= MAX_THREADS:
                break

    log.info("Done. %d threads scanned.", thread_count)
    log.info("New nested arguments found : %d", len(nested_args))
    log.info("Skipped (quality filter)   : %d", skipped_quality)
    log.info("Skipped (already in dataset): %d", skipped_duplicate)

    with open(OUTPUT, "w", encoding="utf-8") as f:
        json.dump(nested_args, f, indent=2)
    log.info("Saved -> %s", OUTPUT)
    log.info("")
    log.info("Next step: enrich on the cluster:")
    log.info("  python enrich_with_llm.py --input %s --output arguments_nested_enriched.json", OUTPUT)


if __name__ == "__main__":
    main()
