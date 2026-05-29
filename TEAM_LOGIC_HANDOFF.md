# Team Elasticsearch — API Handoff for Team Logic
##  Prerequisite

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
- **1,683 quality-flagged** arguments (score >= 3, proxy for delta)
- **241 LLM-enriched** arguments (proper claims + premises + stance)
- **Other ~4,161** arguments have basic claims from heuristic extraction

---

## Endpoint 1: GET /arguments

Returns all arguments matching a topic (exact match).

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
| premises | list[string] | Supporting reasons (empty for non-enriched args) |
| stance | string | `for` / `against` / `nuanced` |
| quality_signal | bool | `true` if score >= 3 (high-quality proxy) |
| votes_normalized | float | Comment score / 100 |

---

## Endpoint 2: POST /similarity-search

Returns top-N most similar arguments to your input text.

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

### Response

```json
{
  "query_argument": "smoking causes lung cancer",
  "similar_arguments": [
    {
      "id": "cmv_39_7",
      "topic": "CMV: I think the effects of smoking are worth the risk",
      "claim": "The longer you smoke, the harder it becomes to quit",
      "premises": [
        "Nicotine dependency increases over time",
        "Cellular damage compounds with continued use"
      ],
      "stance": "against",
      "similarity_score": 13.76,
      "quality_signal": true
    }
  ],
  "count": 3
}
```

### Notes on similarity_score

- Uses Elasticsearch BM25 (keyword-based ranking)
- **Higher = more similar**
- NOT normalized to 0-1 (relative scoring)
- Typical good match: > 10
- Typical great match: > 20

---

## Endpoint 3: GET /health

Server health check.

```bash
curl http://141.54.159.66:8000/health
```

Returns: `{"status":"ok"}`

---

## Recommended Scoring Workflow

```
1. Get reference arguments for the debate topic:
   GET /arguments?topic=<TOPIC>

2. For each debater's extracted argument, find best matches:
   POST /similarity-search
   Body: {"argument": "<DEBATER_ARGUMENT>", "top_n": 5}

3. Compute score:
   - Coverage = (# reference args debater addressed) / (# total reference args)
   - Quality = average similarity_score of matches
   - Final = coverage × quality

4. Optionally filter quality_signal=true for stronger references
```

---

## Tips for Best Results

- **Use natural language** — full sentences work best
- **Don't pre-process** — send raw text from transcripts
- **Prefer enriched args** (non-empty `premises`) for richer comparison data
- **Check quality_signal** when picking reference set

---

## Known Limitations

| Limitation | Impact | Future Fix |
|-----------|--------|-----------|
| BM25 keyword search | "smoking" ≠ "tobacco" | Add vector embeddings |
| Only 250 LLM-enriched | Others have basic claims | Run LLM longer (~24h) |
| quality_signal is score-based | Not true delta detection | Need dataset format change |

---

## Troubleshooting

**Connection refused?**  
→ Ensure you're on Webis network. Test: `ping 141.54.159.66`

**Empty result on `/arguments`?**  
→ `topic` must be an exact match. Use `/similarity-search` for fuzzy matching.

**Slow response (> 1 sec)?**  
→ Usually ES cluster load. Contact maintainer.

---

## Contact

- **Maintainer:** [Your Name]
- **Lab machine:** webislab37 (141.54.159.66)
- **Index name:** `wstud-rosenmeet-cmv-arguments`
- **Source code:** `/home/joso1563/debate-elasticsearch`

Ping me on Slack/email for issues or requests.
