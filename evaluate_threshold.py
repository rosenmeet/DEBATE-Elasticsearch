#!/usr/bin/env python3
"""
Manually evaluate semantic search results to determine a good min_score threshold.

For each query, shows results with their scores. You judge: relevant (1) or not (0).
At the end, shows where the score boundary between relevant/irrelevant falls.

Run: python evaluate_threshold.py
"""
import requests
import json

API_URL = "http://localhost:8000/semantic-search"

TEST_QUERIES = [
    "American Psychiatric Association transgender mental illness",
    "government should regulate technology companies",
    "free speech should have limits",
    "capitalism creates inequality",
    "social media harms mental health",
    "climate change is caused by humans",
    "eating meat is morally wrong",
    "college education is too expensive",
    "video games cause violence",
    "artificial intelligence threatens jobs",
]

TOP_N = 5

relevant_scores   = []
irrelevant_scores = []

print("=" * 70)
print("SEMANTIC SEARCH THRESHOLD EVALUATION")
print("For each result: enter 1 if relevant to the query, 0 if not.")
print("=" * 70)

for i, query in enumerate(TEST_QUERIES, 1):
    print(f"\n[{i}/{len(TEST_QUERIES)}] QUERY: \"{query}\"")
    print("-" * 70)

    try:
        resp = requests.post(API_URL, json={"argument": query, "top_n": TOP_N}, timeout=30)
        resp.raise_for_status()
        results = resp.json().get("similar_arguments", [])
    except Exception as e:
        print(f"  ERROR: {e}")
        continue

    for j, a in enumerate(results, 1):
        print(f"\n  Result {j}  (score: {a['similarity_score']:.4f}  quality: {a['quality_signal']})")
        print(f"  Topic : {a['topic'][:70]}")
        print(f"  Claim : {a['claim']}")
        if a.get("premises"):
            print(f"  Premises:")
            for p in a["premises"]:
                print(f"    - {p}")

        while True:
            val = input("  Relevant? (1=yes / 0=no / s=skip query): ").strip()
            if val in ("0", "1", "s"):
                break
            print("  Please enter 1, 0, or s")

        if val == "s":
            break
        elif val == "1":
            relevant_scores.append(a["similarity_score"])
        else:
            irrelevant_scores.append(a["similarity_score"])

print("\n" + "=" * 70)
print("RESULTS")
print("=" * 70)

if relevant_scores:
    print(f"\nRelevant results   ({len(relevant_scores)} total):")
    print(f"  Min score: {min(relevant_scores):.4f}")
    print(f"  Max score: {max(relevant_scores):.4f}")
    print(f"  Avg score: {sum(relevant_scores)/len(relevant_scores):.4f}")
    print(f"  All scores: {sorted(relevant_scores, reverse=True)}")

if irrelevant_scores:
    print(f"\nIrrelevant results ({len(irrelevant_scores)} total):")
    print(f"  Min score: {min(irrelevant_scores):.4f}")
    print(f"  Max score: {max(irrelevant_scores):.4f}")
    print(f"  Avg score: {sum(irrelevant_scores)/len(irrelevant_scores):.4f}")
    print(f"  All scores: {sorted(irrelevant_scores, reverse=True)}")

if relevant_scores and irrelevant_scores:
    min_relevant   = min(relevant_scores)
    max_irrelevant = max(irrelevant_scores)
    print(f"\nLowest relevant score  : {min_relevant:.4f}")
    print(f"Highest irrelevant score: {max_irrelevant:.4f}")
    if min_relevant > max_irrelevant:
        threshold = (min_relevant + max_irrelevant) / 2
        print(f"\n✓ Clean separation! Suggested threshold: {threshold:.2f}")
    else:
        overlap = [s for s in irrelevant_scores if s >= min_relevant]
        print(f"\n! Overlap exists ({len(overlap)} irrelevant results above {min_relevant:.4f})")
        print(f"  Suggested threshold (conservative): {min_relevant:.2f}")
        print(f"  Suggested threshold (aggressive)  : {max_irrelevant:.2f}")

# Save raw data
with open("threshold_evaluation.json", "w") as f:
    json.dump({
        "relevant_scores": sorted(relevant_scores, reverse=True),
        "irrelevant_scores": sorted(irrelevant_scores, reverse=True),
    }, f, indent=2)
print("\nRaw scores saved to threshold_evaluation.json")
