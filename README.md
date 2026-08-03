# Elasticsearch Argument Retrieval API — LLM Debate Arena

FastAPI + Elasticsearch service that retrieves and scores debate arguments for the LLM Debate Arena project. Built on 4,612+ enriched Reddit r/ChangeMyView (CMV) arguments, combining BM25 keyword search, dense vector semantic search, and pre-computed topic/argument clustering with claim- and premise-level scoring.

## Dataset

- 4,612+ arguments across 435 unique debate topics (500 CMV threads, including ~121 nested-reply delta arguments recovered beyond the original top-level-only extraction)
- 134+ delta-flagged arguments (verified via DeltaBot comment tree — arguments that historically changed someone's view)
- Every argument LLM-enriched into claim + premises + stance via llama3.1:8b
- Three 384-dim embeddings per argument (all-MiniLM-L6-v2): combined (claim+premises), claim-only, and per-premise
- Pre-computed topic clusters and argument clusters with quality aggregates (cluster_data.py)

## Setup

**1. Clone and create a virtual environment:**

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

**2. Create a `.env` file:**

```env
ELASTICSEARCH_HOST=https://your-elasticsearch-host
ELASTICSEARCH_API_KEY=your-api-key
INDEX_NAME=your-index-name
```

`app.py` authenticates via `ELASTICSEARCH_API_KEY`; `setup.py` may additionally expect `ELASTICSEARCH_USER`/`ELASTICSEARCH_PASSWORD` depending on your cluster's auth setup.

**3. Build the dataset (full pipeline):**

```bash
python3 prepare_data.py              # base top-level CMV extraction
python3 extract_nested_args.py       # recover nested-reply delta arguments
python3 enrich_with_llm.py --input arguments_nested_raw.json --output arguments_nested_enriched.json
python3 merge_nested_args.py
python3 fix_delta_signals.py
python3 generate_embeddings.py       # combined + claim + premise embeddings
python3 cluster_data.py              # topic & argument clustering
```

**4. Create the index and load data:**

```bash
python3 setup.py
python3 index_data.py
```

**5. Start the API:**

```bash
python3 app.py
```

Interactive docs: `http://localhost:8000/docs`

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | /health | Liveness check |
| GET | /arguments?topic=X&fuzzy= | Reference arguments for a topic — exact match, or fuzzy full-text fallback |
| POST | /similarity-search | BM25 keyword search |
| POST | /semantic-search | Vector semantic search, with quality_only and min_score filters (recommended threshold: 1.5) |
| GET | /topic-cluster?topic=X&quality_aggregation= | All arguments in the same pre-computed topic cluster as a given topic |
| POST | /granular-similarity | Match scoring at claim-level and premise-level, in addition to overall similarity |
| GET | /topic-cluster-stats/{cluster_id} | Quality/stance statistics for an argument cluster |

Similarity scores range 1.0 (unrelated) to 2.0 (identical); 1.5+ is a reasonable match threshold, 1.65+ is high-confidence.

See TEAM_LOGIC_HANDOFF.md for full request/response examples and the recommended scoring workflow (coverage, delta, claim depth, premise depth).

## Example Requests

```bash
curl http://localhost:8000/health

curl "http://localhost:8000/arguments?topic=democracy&fuzzy=true"

curl -X POST http://localhost:8000/semantic-search \
  -H "Content-Type: application/json" \
  -d '{"argument": "government should be democratic", "top_n": 5, "min_score": 1.5}'

curl "http://localhost:8000/topic-cluster?topic=Guns%20should%20be%20banned"

bash test_api.sh   # smoke tests for all endpoints
```

## Architecture

```
CMV data (Zenodo)
      |
      +--> prepare_data.py -----------> top-level arguments
      +--> extract_nested_args.py ----> nested delta arguments
                    |
                    v
          enrich_with_llm.py (claim, premises, stance -- llama3.1:8b)
                    |
      merge_nested_args.py -> fix_delta_signals.py
                    |
                    v
          generate_embeddings.py (combined / claim / premise vectors)
                    |
                    v
          cluster_data.py (topic clusters, argument clusters)
                    |
                    v
setup.py ------> Elasticsearch index <------ index_data.py (bulk load)
                    |
                    v
               FastAPI (app.py)
    /health  /arguments  /similarity-search  /semantic-search
    /topic-cluster  /granular-similarity  /topic-cluster-stats
```

## File Overview

| File | Purpose |
|---|---|
| prepare_data.py | Downloads CMV dataset, extracts top-level (depth 0) arguments |
| extract_nested_args.py | Recovers nested-reply (depth >= 1) delta arguments missed by prepare_data.py |
| enrich_with_llm.py | LLM enrichment -- claim, premises, stance |
| merge_nested_args.py | Merges nested-enriched arguments into the main dataset |
| fix_delta_signals.py / fix_quality_signal.py / patch_quality_signals.py | Delta/quality signal correction utilities |
| generate_embeddings.py | Generates combined, claim, and premise embeddings |
| cluster_data.py | Pre-computes topic and argument clusters |
| create_top_subset.py | Builds a high-quality subset of arguments |
| setup.py | Creates the Elasticsearch index with mappings |
| index_data.py | Bulk-indexes the dataset into Elasticsearch |
| app.py | FastAPI server exposing the search/scoring endpoints |
| evaluate_search.py / evaluate_threshold.py | Search quality and score-threshold evaluation scripts |
| test_api.sh | curl-based smoke tests for all endpoints |

## Known Limitations

- ~20-30% of topics don't cluster (topic_cluster_id = -1); /topic-cluster falls back to exact-topic matching for these.
- Premise-level reranking runs in Python for ES 7.x compatibility (no native nested ANN), adding ~50-100ms per /granular-similarity call.
- /arguments requires an exact topic string unless ?fuzzy=true is set.

## What's Next

- Native ANN premise scoring on ES 8.x
- Expand delta-argument coverage beyond the current 500-thread sample
- Tune BM25 vs. semantic-search blending for /similarity-search
