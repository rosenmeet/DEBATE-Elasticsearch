# Elasticsearch Team – Debate Pipeline

## Quick Setup (5 minutes)

**1. Create `.env` file:**
```env
ELASTICSEARCH_HOST=https://elasticsearch.srv.webis.de
ELASTICSEARCH_USER=your-username
ELASTICSEARCH_PASSWORD=your-password
INDEX_NAME=wstud-yourname-cmv-arguments
```

**2. Install dependencies:**
```bash
pip install python-dotenv fastapi uvicorn elasticsearch pydantic
```

**3. Create the index:**
```bash
python3 setup.py
```

**4. Download and prepare data:**
```bash
python3 prepare_data.py
```

**5. Start the API server** (leave running):
```bash
python3 app.py
```

**6. In a new terminal, index the data:**
```bash
python3 index_data.py
```

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/health` | Check API status |
| `GET` | `/arguments?topic=X` | Fetch arguments by topic |
| `POST` | `/similarity-search` | Find similar arguments |

Interactive docs: `http://localhost:8000/docs`

---

## Example Requests

**Health check:**
```bash
curl http://localhost:8000/health
```

**Fetch arguments by topic:**
```bash
curl "http://localhost:8000/arguments?topic=democracy"
```

**Similarity search:**
```bash
curl -X POST http://localhost:8000/similarity-search \
  -H "Content-Type: application/json" \
  -d '{"argument": "government should be democratic", "top_n": 3}'
```

**Run all tests:**
```bash
bash test_api.sh
```

---

## Architecture

```
CMV data (Zenodo)
      │
      ▼
prepare_data.py  ──►  arguments_sample.json
                                │
                                ▼
setup.py  ──────────►  Elasticsearch index
                                │
                      index_data.py (bulk load)
                                │
                                ▼
                           FastAPI (app.py)
                                │
                    ┌───────────┴───────────┐
                    ▼                       ▼
             /arguments          /similarity-search
           (term search)         (multi_match search)
                    │                       │
                    └───────────┬───────────┘
                                ▼
                           Team Logic
```

---

## File Overview

| File | Purpose |
|------|---------|
| `.env` | Credentials and config (never commit) |
| `setup.py` | Creates the Elasticsearch index with mappings |
| `prepare_data.py` | Downloads CMV dataset, extracts 20 threads × top 3 comments |
| `index_data.py` | Bulk-indexes `arguments_sample.json` into Elasticsearch |
| `app.py` | FastAPI server exposing the search endpoints |
| `test_api.sh` | curl-based smoke tests for all endpoints |

---

## What's Next

- Scale to 500+ threads by increasing `NUM_THREADS` in `prepare_data.py`
- Add vector embeddings for semantic similarity search
- Improve similarity search with BM25 tuning or dense retrieval
