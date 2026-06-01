#!/usr/bin/env python3
"""
Sync quality_signal from arguments_enriched.json into arguments_with_embeddings.json.
Run this after fix_delta_signals.py if generate_embeddings.py was run before it.

Run: python patch_quality_signals.py
"""
import json
from pathlib import Path

ENRICHED   = "arguments_enriched.json"
EMBEDDINGS = "arguments_with_embeddings.json"

with open(ENRICHED, encoding="utf-8") as f:
    enriched = json.load(f)

quality_map = {a["id"]: a.get("quality_signal", False) for a in enriched}
print(f"Delta-worthy args in {ENRICHED}: {sum(quality_map.values())}")

with open(EMBEDDINGS, encoding="utf-8") as f:
    embedded = json.load(f)

patched = 0
for arg in embedded:
    new_val = quality_map.get(arg["id"], False)
    if new_val != arg.get("quality_signal"):
        arg["quality_signal"] = new_val
        patched += 1

print(f"Updated {patched} documents in {EMBEDDINGS}")

tmp = EMBEDDINGS + ".tmp"
with open(tmp, "w", encoding="utf-8") as f:
    json.dump(embedded, f, indent=2)
Path(tmp).replace(EMBEDDINGS)
print("Done.")
