# Team Elasticsearch — API Handoff for Team Logic

## Prerequisite

You must be connected to the **Webis VPN** to reach the API.  
Once connected, `141.54.159.66` is accessible normally.

## Quick Start

**Base URL:** `http://141.54.159.66:8000`

**Test from your machine:**
```bash
curl http://141.54.159.66:8000/health
```

Returns: `{"status":"ok"}` — you're connected!

Interactive docs: `http://141.54.159.66:8000/docs`

---

## What's Available

- **4,402+ arguments** from 500 CMV (Change My View) threads (+ ~121 recovered nested delta args after reindex)
- **435 unique debate topics**  
- **134+ delta-flagged** arguments (verified via DeltaBot comment tree)
- **All arguments** LLM-enriched with claims, premises, and stance via `llama3.1:8b`
- **Three embedding types** per argument (384-dim, `all-MiniLM-L6-v2`):
  - `embedding` — claim + all premises concatenated (existing, used by /semantic-search)
  - `claim_embedding` — claim text only
  - `premise_embeddings` — one vector per premise
- **Pre-computed topic clusters** and **argument clusters** with quality aggregates

---

## Endpoints Overview

| Method | Endpoint | What it does |
|--------|----------|--------------|
| `GET` | `/health` | Liveness check |
| `GET` | `/arguments?topic=X` | All reference arguments for a topic (exact match, or fuzzy with `?fuzzy=true`) |
| `POST` | `/similarity-search` | BM25 keyword search |
| `POST` | `/semantic-search` | Vector search — finds conceptually similar args ⭐ recommended |
| `GET` | `/topic-cluster?topic=X` | **NEW** — all args in the same topic cluster as the given topic |
| `POST` | `/granular-similarity` | **NEW** — match scores at claim level AND premise level separately |
| `GET` | `/topic-cluster-stats/{cluster_id}` | **NEW** — quality stats for a cluster |

---

## Endpoint 1: GET /arguments

Returns all reference arguments for a debate topic.

### Request

```
GET /arguments?topic=<TOPIC_STRING>
GET /arguments?topic=<TOPIC_STRING>&fuzzy=true   ← NEW: falls back to full-text if exact match finds nothing
```

### Response

```json
{
  "topic": "CMV: Toronto is the best city in North America",
  "count": 14,
  "match_type": "exact",
  "arguments": [
    {
      "id": "cmv_42_3",
      "claim": "Toronto has the best food scene in North America",
      "premises": ["Diversity of cuisines unmatched", "Multiple Michelin-starred restaurants"],
      "stance": "for",
      "quality_signal": true,
      "votes_normalized": 0.05
    }
  ]
}
```

**New field:** `match_type` — `"exact"` (term matched) or `"fuzzy"` (full-text fallback). Callers that don't use `?fuzzy=true` will always see `"exact"`.

---

## Endpoint 2: POST /similarity-search

Keyword-based (BM25) search. Unchanged from v1.

```json
{ "argument": "<text>", "top_n": 5 }
```

---

## Endpoint 3: POST /semantic-search  ⭐ recommended

Vector-based search. Unchanged from v1.

```json
{ "argument": "<text>", "top_n": 5, "quality_only": false, "min_score": 0.0 }
```

See v1 docs for `min_score` guidance (recommended: 1.5).

---

## Endpoint 4: GET /topic-cluster  ✨ NEW

Given a debate topic, returns **all reference arguments in the same pre-computed topic cluster** — a semantic neighbourhood of related topics, not just exact-string matches.

Clustering is offline (precomputed in `cluster_data.py`), so this is fast at query time.

### Request

```
GET /topic-cluster?topic=<TOPIC_STRING>&quality_aggregation=max
```

- `topic` (required) — debate topic text, exact or paraphrase
- `quality_aggregation` (optional, default `max`) — sort results by `max` or `avg` votes_normalized of each argument cluster

### Response

```json
{
  "query_topic": "CMV: Guns should be banned",
  "topic_cluster_id": 7,
  "quality_aggregation": "max",
  "argument_count": 83,
  "arguments": [
    {
      "id": "cmv_112_4",
      "topic": "CMV: Gun control is necessary in the US",
      "claim": "Gun ownership increases homicide rates.",
      "premises": ["Studies show states with stricter laws have fewer deaths."],
      "stance": "against",
      "quality_signal": true,
      "votes_normalized": 0.12,
      "argument_cluster_id": 42,
      "cluster_quality_max": 0.18,
      "cluster_quality_avg": 0.09,
      "cluster_delta_fraction": 0.33,
      "cluster_member_count": 6
    }
  ]
}
```

### Field Reference (new fields)

| Field | Type | Description |
|-------|------|-------------|
| topic_cluster_id | int | Cluster this topic belongs to (-1 = no cluster / noise) |
| argument_cluster_id | int | Argument sub-cluster within the topic cluster |
| cluster_quality_max | float | Max votes_normalized across all args in this argument cluster |
| cluster_quality_avg | float | Mean votes_normalized across all args in this argument cluster |
| cluster_delta_fraction | float | Fraction of args in this argument cluster with quality_signal=true |
| cluster_member_count | int | Number of arguments in this argument cluster |

### Use in scoring pipeline

```python
# Richer reference set: get all args from the topic cluster (not just exact-topic)
GET /topic-cluster?topic=<DEBATE_TOPIC>&quality_aggregation=max

# Within the cluster, sort by cluster_quality_max to surface the best argument groups
# cluster_delta_fraction tells you how "proven" (delta-earning) each argument group is
```

---

## Endpoint 5: POST /granular-similarity  ✨ NEW

Extended semantic search that returns match scores at **three granularities**:

| Score | Based on | Answers |
|-------|----------|---------|
| `overall_score` | combined claim+premises embedding | Did the debater address the same general point? |
| `claim_score` | claim-only embedding | Did they make the same core assertion? |
| `best_premise_score` | best matching premise embedding | Did they back it up with the same evidence? |

### Request

```json
{
  "argument": "Full argument text (used for overall_score retrieval)",
  "claim": "The core assertion only (used for claim_score)",
  "premises": ["Supporting reason 1", "Supporting reason 2"],
  "top_n": 5,
  "quality_only": false,
  "min_score": 0.0
}
```

- Provide at least one of `argument`, `claim`, or `premises`.
- `argument` is used to retrieve candidates from ES (combined embedding query).
- `claim` and `premises` are encoded separately for reranking in Python.
- `min_score` filters on `overall_score`.

### Response

```json
{
  "query_argument": "Guns cause more harm than protection...",
  "count": 5,
  "results": [
    {
      "id": "cmv_112_4",
      "topic": "CMV: Gun control is necessary in the US",
      "claim": "Gun ownership increases homicide rates.",
      "premises": ["Studies show states with stricter laws have fewer deaths."],
      "stance": "against",
      "quality_signal": true,
      "overall_score": 1.74,
      "claim_score": 1.68,
      "best_premise_score": 1.81,
      "premise_scores": [1.81, 1.54],
      "topic_cluster_id": 7,
      "argument_cluster_id": 42,
      "cluster_quality_max": 0.18,
      "cluster_quality_avg": 0.09,
      "cluster_member_count": 6
    }
  ]
}
```

### Interpretation guide

| Signal | What it means for scoring |
|--------|--------------------------|
| `overall_score > 1.5` | Debater addressed a semantically similar reference point |
| `claim_score > 1.5` | The debater's core assertion matches this reference claim |
| `best_premise_score > 1.5` | At least one of the debater's premises supports the reference point |
| `claim_score high, premise_scores low` | Claim-level coverage but no premise depth |
| `premise_scores high, claim_score low` | Premise-level support without the same central claim |

### Recommended scoring workflow (updated)

```
1. Get reference arguments for the debate topic (semantic neighbourhood):
   GET /topic-cluster?topic=<DEBATE_TOPIC>

2. For each debater's argument, get granular match scores:
   POST /granular-similarity
   Body: {
     "argument": "<FULL_DEBATER_TEXT>",
     "claim": "<DEBATER_CLAIM>",
     "premises": ["<PREMISE_1>", "<PREMISE_2>"],
     "top_n": 5,
     "min_score": 1.4
   }

3. Compute scores:
   - Coverage      = reference args addressed / total reference args
   - Delta         = best match has quality_signal=true AND overall_score >= 1.5
   - Claim depth   = average claim_score across matched reference args
   - Premise depth = average best_premise_score across matched reference args
   - Cluster quality = cluster_quality_max of the best-matched argument cluster
```

---

## Endpoint 6: GET /topic-cluster-stats/{cluster_id}  ✨ NEW (bonus)

Per-topic-cluster statistics. Use `topic_cluster_id` from a `/topic-cluster` or `/granular-similarity` response.

### Request

```
GET /topic-cluster-stats/7
```

### Response

```json
{
  "cluster_id": 7,
  "argument_count": 83,
  "avg_quality_signal": 0.13,
  "avg_votes_normalized": 0.043,
  "stance_distribution": {
    "against": 51,
    "for": 12,
    "nuanced": 20
  },
  "topics": [
    "CMV: Gun control is necessary in the US",
    "CMV: Guns should be banned in America",
    "CMV: The second amendment is outdated"
  ]
}
```

---

## Endpoint 7: GET /health

```bash
curl http://141.54.159.66:8000/health
```

Returns: `{"status":"ok"}`

---

## Notes on similarity_score / overall_score

- Range: 1.0 to 2.0 (cosine similarity + 1.0)
- **2.0** = identical, **1.0** = unrelated
- Recommended threshold: **1.5** (below this → treat as weak match)
- High confidence: > 1.65

---

## Known Limitations

| Limitation | Impact |
|-----------|--------|
| Topic cluster -1 | ~20–30% of topics may not cluster (noise). /topic-cluster falls back to exact-topic for these. |
| Premise scoring in Python | premise_scores require ES 8.x for native ANN. On 7.x, candidates are retrieved by combined embedding then reranked in Python — adds ~50–100ms. |
| `/arguments` exact match | `topic` must be exact string for v1 path; use `?fuzzy=true` for paraphrase tolerance. |

---

## Contact

- **Maintainer:** Rosenmeet
- **Lab machine:** webislab37 (141.54.159.66)
- **Index name:** `wstud-rosenmeet-cmv-arguments`
- **Source code:** `/home/joso1563/debate-elasticsearch`

Ping me on Slack/email for issues or requests.
