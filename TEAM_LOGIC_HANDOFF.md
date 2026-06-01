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

---

## What's Available

- **4,402 arguments** from 500 CMV (Change My View) threads
- **435 unique debate topics**
- **134 delta-flagged** arguments (verified via DeltaBot comment tree — these are arguments that actually changed the OP's mind)
- **All 4,402 arguments** LLM-enriched with claims, premises, and stance via `llama3.1:8b`
- **Vector embeddings** on every argument (384-dim, `all-MiniLM-L6-v2`) — enables semantic search

---

## Endpoints Overview

| Method | Endpoint | What it does |
|--------|----------|--------------|
| `GET` | `/health` | Liveness check |
| `GET` | `/arguments?topic=X` | All reference arguments for a topic (exact match) |
| `POST` | `/similarity-search` | BM25 keyword search — fast, exact word matching |
| `POST` | `/semantic-search` | Vector search — finds conceptually similar args even with different words |

Interactive docs: `http://141.54.159.66:8000/docs`

---

## Endpoint 1: GET /arguments

Returns all reference arguments for a debate topic. Use this to build the **reference set** for coverage scoring.

### Request

```
GET /arguments?topic=<TOPIC_STRING>
```

### Example

```bash
curl "http://141.54.159.66:8000/arguments?topic=CMV%3A%20Toronto%20is%20the%20best%20city%20in%20North%20America"
```

### Response

```json
{
  "topic": "CMV: Toronto is the best city in North America",
  "count": 14,
  "arguments": [
    {
      "id": "cmv_42_3",
      "claim": "Toronto has the best food scene in North America",
      "premises": [
        "Diversity of cuisines unmatched in other cities",
        "Multiple Michelin-starred restaurants",
        "Affordable compared to NYC or SF"
      ],
      "stance": "for",
      "quality_signal": true,
      "votes_normalized": 0.05
    }
  ]
}
```

### Field Reference

| Field | Type | Description |
|-------|------|-------------|
| id | string | Unique argument ID (e.g., `cmv_42_3`) |
| claim | string | Main assertion of the argument |
| premises | list[string] | Supporting reasons (up to 4, LLM-extracted) |
| stance | string | `for` / `against` / `nuanced` relative to the OP's position |
| quality_signal | bool | `true` = argument earned a delta (verified via DeltaBot) |
| votes_normalized | float | Reddit comment score / 100 |

---

## Endpoint 2: POST /similarity-search

Keyword-based (BM25) search. Fast and good when words overlap directly.

### Request

```
POST /similarity-search
Content-Type: application/json

{
  "argument": "<your argument text>",
  "top_n": 5
}
```

- `argument` (required, string) — text to find matches for
- `top_n` (optional, int, default=5, max=50) — number of results

### Example

```bash
curl -X POST http://141.54.159.66:8000/similarity-search \
  -H "Content-Type: application/json" \
  -d '{"argument": "smoking causes lung cancer", "top_n": 3}'
```

### Notes

- Uses Elasticsearch BM25 — higher score = more similar
- Score is NOT normalized (relative, not 0–1)
- Fails on synonyms: "smoking" ≠ "tobacco" → use `/semantic-search` for that

---

## Endpoint 3: POST /semantic-search ⭐ recommended

Vector-based search using sentence embeddings. Finds conceptually similar arguments even when the exact words differ.

### Request

```
POST /semantic-search
Content-Type: application/json

{
  "argument": "<your argument text>",
  "top_n": 5,
  "quality_only": false
}
```

- `argument` (required, string) — text to find matches for
- `top_n` (optional, int, default=5, max=50) — number of results
- `quality_only` (optional, bool, default=false) — if `true`, restricts results to delta-flagged arguments only

### Example — general search

```bash
curl -X POST http://141.54.159.66:8000/semantic-search \
  -H "Content-Type: application/json" \
  -d '{"argument": "governments should not spy on citizens", "top_n": 3}'
```

### Example — delta-quality arguments only

```bash
curl -X POST http://141.54.159.66:8000/semantic-search \
  -H "Content-Type: application/json" \
  -d '{"argument": "governments should not spy on citizens", "top_n": 3, "quality_only": true}'
```

### Response (same shape as /similarity-search)

```json
{
  "query_argument": "governments should not spy on citizens",
  "similar_arguments": [
    {
      "id": "cmv_225_1",
      "topic": "CMV: You have nothing to fear if you have nothing to hide",
      "claim": "Privacy is important because it protects individuals from abuse by those in power.",
      "premises": [
        "Surveillance powers can be used by both good and bad actors.",
        "Governments are not always trustworthy."
      ],
      "stance": "against",
      "similarity_score": 1.74,
      "quality_signal": false
    }
  ],
  "count": 3
}
```

### Notes on similarity_score (semantic)

- Score range: 1.0 to 2.0 (cosine similarity + 1)
- **Higher = more similar** (2.0 = identical, 1.0 = unrelated)
- Typical good match: > 1.5
- Typical great match: > 1.7

### Choosing a min_score threshold

We evaluated 50 results manually across 10 queries. Key findings:

| | Score range |
|---|---|
| Relevant results (32) | 1.44 – 1.81 |
| Irrelevant results (18) | 1.36 – 1.65 |

There is **no perfect threshold** — relevant and irrelevant results overlap between 1.44 and 1.65.

**Recommended: `min_score: 1.5`** as a pragmatic middle ground.
- Below 1.44 → almost certainly irrelevant, safe to discard
- 1.44 – 1.65 → grey zone, treat as a weak match
- Above 1.65 → high confidence match

For the **Delta metric** specifically, use `min_score: 1.5` with `quality_only: true`. If the result count is 0, it means no verified delta argument exists for that claim — this is a valid and honest signal, not an error.

---

## Endpoint 4: GET /health

```bash
curl http://141.54.159.66:8000/health
```

Returns: `{"status":"ok"}`

---

## Recommended Scoring Workflow

```
1. Get reference arguments for the debate topic:
   GET /arguments?topic=<TOPIC>

2. For each debater's argument, find best matches in reference set:
   POST /semantic-search
   Body: {"argument": "<DEBATER_ARGUMENT>", "top_n": 5}

3. Compute scores:
   - Coverage  = (# reference args debater addressed) / (# total reference args)
   - Delta     = does the best match have quality_signal=true?
   - Votes     = votes_normalized of the best matching argument
   - Similarity = similarity_score of the best match

4. For high-confidence delta scoring, use quality_only=true to restrict
   matching to the 134 verified delta arguments.
```

---

## Tips for Best Results

- **Use `/semantic-search` over `/similarity-search`** — it handles synonyms and concept-level matching
- **Use natural language** — full sentences work best, don't pre-process
- **Use `quality_only=true`** when you specifically need the Delta metric
- **Use `/arguments?topic=`** to get the full reference set for coverage calculation

---

## Known Limitations

| Limitation | Impact |
|-----------|--------|
| 134 delta args across 435 topics | Not every topic has a delta-flagged reference argument |
| Semantic search scores all 4,402 docs | Slightly slower than BM25 (~200–500ms) |
| Topic must be exact string for `/arguments` | Use copy-paste from the dataset, not paraphrase |

---

## Troubleshooting

**Connection refused?**  
→ Ensure you're on Webis VPN. Test: `ping 141.54.159.66`

**Empty result on `/arguments`?**  
→ `topic` must be an exact match. Copy the topic string from the dataset directly.

**`quality_only=true` returns 0 results?**  
→ No delta-flagged argument exists for that topic. Fall back to `quality_only=false`.

**Slow response (> 1 sec)?**  
→ Usually ES cluster load. Contact maintainer.

---

## Contact

- **Maintainer:** Rosenmeet
- **Lab machine:** webislab37 (141.54.159.66)
- **Index name:** `wstud-rosenmeet-cmv-arguments`
- **Source code:** `/home/joso1563/debate-elasticsearch`

Ping me on Slack/email for issues or requests.
