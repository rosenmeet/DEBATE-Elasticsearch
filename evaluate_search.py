#!/usr/bin/env python3
import requests, json

API_URL = "http://localhost:8000/similarity-search"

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
TOP_N = 3

def run_query(argument):
    try:
        resp = requests.post(API_URL, json={"argument": argument, "top_n": TOP_N}, timeout=30)
        resp.raise_for_status()
        return resp.json()
    except Exception as e:
        print(f"  ERROR: {e}")
        return None

def main():
    print("=" * 70)
    print("SIMILARITY SEARCH EVALUATION  --  Precision@3")
    print("=" * 70)
    print(f"\nRunning {len(TEST_QUERIES)} test queries")
    print("Enter: 1 = relevant, 0 = not relevant\n")

    total_relevant = 0
    total_results = 0
    per_query_scores = []

    for i, query in enumerate(TEST_QUERIES, 1):
        print("\n" + "-" * 70)
        print(f"QUERY {i}/{len(TEST_QUERIES)}: \"{query}\"")
        print("-" * 70)
        result = run_query(query)
        if not result or not result.get("similar_arguments"):
            print("  No results. Skipping.")
            per_query_scores.append(0.0)
            continue
        query_relevant = 0
        results = result["similar_arguments"]
        for j, arg in enumerate(results, 1):
            claim = arg.get("claim", "")[:100]
            score = arg.get("similarity_score", 0)
            print(f"\n  Result {j} (score: {score:.2f}):")
            print(f"  Claim: {claim}")
            while True:
                judgment = input(f"  Relevant? (1=yes, 0=no): ").strip()
                if judgment in ("0", "1"):
                    break
                print("  Please enter 1 or 0")
            if judgment == "1":
                query_relevant += 1
                total_relevant += 1
            total_results += 1
        precision = query_relevant / len(results) if results else 0
        per_query_scores.append(precision)
        print(f"\n  >> Query Precision@{TOP_N}: {precision:.2f} ({query_relevant}/{len(results)})")

    print("\n" + "=" * 70)
    print("EVALUATION SUMMARY")
    print("=" * 70)
    overall = total_relevant / total_results if total_results else 0
    print(f"\nTotal queries:        {len(TEST_QUERIES)}")
    print(f"Total results judged: {total_results}")
    print(f"Total relevant:       {total_relevant}")
    print(f"\n  >>> OVERALL PRECISION@{TOP_N}: {overall:.1%} <<<\n")
    print("Per-query breakdown:")
    for i, (query, score) in enumerate(zip(TEST_QUERIES, per_query_scores), 1):
        bar = "#" * int(score * 20)
        print(f"  Q{i:2d}: {score:.0%} {bar:<20} {query[:45]}")
    summary = {
        "total_queries": len(TEST_QUERIES),
        "total_results": total_results,
        "total_relevant": total_relevant,
        "overall_precision_at_3": round(overall, 3),
        "per_query": [{"query": q, "precision": round(s, 3)} for q, s in zip(TEST_QUERIES, per_query_scores)],
    }
    with open("evaluation_results.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nResults saved to: evaluation_results.json")
    print("=" * 70)

if __name__ == "__main__":
    main()

