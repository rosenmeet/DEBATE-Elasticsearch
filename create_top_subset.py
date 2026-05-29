#!/usr/bin/env python3
"""Create a subset of top 250 args by score for LLM enrichment."""
import json

with open("arguments_sample.json") as f:
    args = json.load(f)

# Sort by score (descending)
args.sort(key=lambda x: x.get("votes_normalized", 0), reverse=True)

# Take top 250
top = args[:250]

with open("arguments_top_quality.json", "w") as f:
    json.dump(top, f, indent=2)

# Stats
scores = [a["votes_normalized"] * 100 for a in top]
print(f"✓ Saved top 250 to arguments_top_quality.json")
print(f"  Score range: {min(scores):.0f} to {max(scores):.0f}")
print(f"  Average score: {sum(scores)/len(scores):.1f}")
print(f"  Unique topics: {len(set(a['topic'] for a in top))}")

