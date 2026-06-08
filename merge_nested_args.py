#!/usr/bin/env python3
"""
Merge arguments_nested_enriched.json into arguments_enriched.json.

Run AFTER enrich_with_llm.py has processed the nested arguments.

Full pipeline after this:
  python fix_delta_signals.py    <- now matches the previously unmatched 121 delta args
  python generate_embeddings.py
  python index_data.py
"""

import json
import logging
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

BASE_FILE = "arguments_enriched.json"
NESTED_FILE = "arguments_nested_enriched.json"


def main():
    log.info("Loading %s ...", BASE_FILE)
    with open(BASE_FILE, encoding="utf-8") as f:
        base = json.load(f)
    log.info("Base dataset: %d arguments", len(base))

    log.info("Loading %s ...", NESTED_FILE)
    with open(NESTED_FILE, encoding="utf-8") as f:
        nested = json.load(f)
    log.info("Nested dataset: %d arguments", len(nested))

    existing_ids = {a["id"] for a in base}
    new_args = [a for a in nested if a["id"] not in existing_ids]
    collisions = len(nested) - len(new_args)
    if collisions:
        log.warning("%d nested args had duplicate IDs — skipped", collisions)

    merged = base + new_args
    log.info("Merged total: %d arguments (+%d new)", len(merged), len(new_args))

    tmp = BASE_FILE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(merged, f, indent=2)
    Path(tmp).replace(BASE_FILE)
    log.info("Saved -> %s", BASE_FILE)
    log.info("")
    log.info("Next steps:")
    log.info("  1. python fix_delta_signals.py")
    log.info("  2. python generate_embeddings.py")
    log.info("  3. python index_data.py")


if __name__ == "__main__":
    main()
