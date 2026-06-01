from dotenv import load_dotenv
from elasticsearch import Elasticsearch, NotFoundError, ConnectionError as ESConnectionError
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field
from sentence_transformers import SentenceTransformer
import os

load_dotenv()

ES_HOST    = os.getenv("ELASTICSEARCH_HOST")
ES_USER    = os.getenv("ELASTICSEARCH_USER")
ES_PASSWORD = os.getenv("ELASTICSEARCH_PASSWORD")
INDEX_NAME = os.getenv("INDEX_NAME")

es = Elasticsearch(
    ES_HOST,
    basic_auth=(ES_USER, ES_PASSWORD),
    verify_certs=True,
)

app = FastAPI(title="Debate Arguments API", version="1.0.0")

_embedding_model = None

def get_embedding_model() -> SentenceTransformer:
    global _embedding_model
    if _embedding_model is None:
        _embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
    return _embedding_model


# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------

class ArgumentOut(BaseModel):
    id: str
    claim: str
    premises: list[str]
    stance: str
    quality_signal: bool
    votes_normalized: float


class ArgumentsResponse(BaseModel):
    topic: str
    count: int
    arguments: list[ArgumentOut]


class SimilarityRequest(BaseModel):
    argument: str
    top_n: int = Field(default=5, ge=1, le=50)


class SimilarArgumentOut(BaseModel):
    id: str
    topic: str
    claim: str
    premises: list[str]
    stance: str
    similarity_score: float
    quality_signal: bool


class SimilarityResponse(BaseModel):
    query_argument: str
    similar_arguments: list[SimilarArgumentOut]
    count: int


class HealthResponse(BaseModel):
    status: str


class SemanticSearchRequest(BaseModel):
    argument: str
    top_n: int = Field(default=5, ge=1, le=50)
    quality_only: bool = Field(default=False, description="Restrict to quality_signal=true arguments")
    min_score: float = Field(default=0.0, ge=0.0, le=2.0, description="Minimum similarity score (1.0–2.0). Results below this are dropped. Suggested: 1.4")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _hit_to_argument(hit: dict) -> ArgumentOut:
    src = hit["_source"]
    return ArgumentOut(
        id=src.get("id", hit["_id"]),
        claim=src.get("claim", ""),
        premises=src.get("premises") or [],
        stance=src.get("stance", ""),
        quality_signal=bool(src.get("quality_signal", False)),
        votes_normalized=float(src.get("votes_normalized", 0.0)),
    )


def _hit_to_similar(hit: dict) -> SimilarArgumentOut:
    src = hit["_source"]
    return SimilarArgumentOut(
        id=src.get("id", hit["_id"]),
        topic=src.get("topic", ""),
        claim=src.get("claim", ""),
        premises=src.get("premises") or [],
        stance=src.get("stance", ""),
        similarity_score=round(float(hit.get("_score", 0.0)), 4),
        quality_signal=bool(src.get("quality_signal", False)),
    )
# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/health", response_model=HealthResponse)
def health():
    return {"status": "ok"}


@app.get("/arguments", response_model=ArgumentsResponse)
def get_arguments(
    topic: str = Query(..., min_length=1, description="Topic to search for"),
):
    query = {
        "query": {
            "term": {"topic": topic}
        },
        "size": 100,
    }
    try:
        resp = es.search(index=INDEX_NAME, body=query)
    except NotFoundError:
        raise HTTPException(status_code=404, detail=f"Index '{INDEX_NAME}' not found.")
    except ESConnectionError as exc:
        raise HTTPException(status_code=503, detail=f"Elasticsearch unavailable: {exc}")
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Search failed: {exc}")

    hits = resp["hits"]["hits"]
    arguments = [_hit_to_argument(h) for h in hits]

    return ArgumentsResponse(
        topic=topic,
        count=len(arguments),
        arguments=arguments,
    )


@app.post("/similarity-search", response_model=SimilarityResponse)
def similarity_search(body: SimilarityRequest):
    query = {
        "query": {
            "multi_match": {
                "query": body.argument,
                "fields": ["claim", "argument"],
                "type": "best_fields",
                "fuzziness": "AUTO",
            }
        },
        "size": body.top_n,
    }
    try:
        resp = es.search(index=INDEX_NAME, body=query)
    except NotFoundError:
        raise HTTPException(status_code=404, detail=f"Index '{INDEX_NAME}' not found.")
    except ESConnectionError as exc:
        raise HTTPException(status_code=503, detail=f"Elasticsearch unavailable: {exc}")
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Search failed: {exc}")

    hits = resp["hits"]["hits"]
    similar = [_hit_to_similar(h) for h in hits]

    return SimilarityResponse(
        query_argument=body.argument[:100],
        similar_arguments=similar,
        count=len(similar),
    )


@app.post("/semantic-search", response_model=SimilarityResponse)
def semantic_search(body: SemanticSearchRequest):
    model = get_embedding_model()
    query_vector = model.encode(
        body.argument,
        normalize_embeddings=True,
    ).tolist()

    inner_query = (
        {"term": {"quality_signal": True}} if body.quality_only else {"match_all": {}}
    )
    query = {
        "query": {
            "script_score": {
                "query": inner_query,
                "script": {
                    "source": "cosineSimilarity(params.query_vector, 'embedding') + 1.0",
                    "params": {"query_vector": query_vector},
                },
            }
        },
        "size": body.top_n,
    }

    try:
        resp = es.search(index=INDEX_NAME, body=query)
    except NotFoundError:
        raise HTTPException(status_code=404, detail=f"Index '{INDEX_NAME}' not found.")
    except ESConnectionError as exc:
        raise HTTPException(status_code=503, detail=f"Elasticsearch unavailable: {exc}")
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Search failed: {exc}")

    hits = resp["hits"]["hits"]
    similar = [_hit_to_similar(h) for h in hits]

    if body.min_score > 0.0:
        similar = [a for a in similar if a.similarity_score >= body.min_score]

    return SimilarityResponse(
        query_argument=body.argument[:100],
        similar_arguments=similar,
        count=len(similar),
    )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=False)
