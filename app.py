from dotenv import load_dotenv
from elasticsearch import Elasticsearch, NotFoundError, ConnectionError as ESConnectionError
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field
from sentence_transformers import SentenceTransformer
import numpy as np
import os

load_dotenv()

ES_HOST    = os.getenv("ELASTICSEARCH_HOST")
ES_USER    = os.getenv("ELASTICSEARCH_USER")
ES_PASSWORD = os.getenv("ELASTICSEARCH_PASSWORD")
ES_API_KEY = os.getenv("ELASTICSEARCH_API_KEY")
INDEX_NAME = os.getenv("INDEX_NAME")

es = Elasticsearch(
    ES_HOST,
    api_key=ES_API_KEY,
    verify_certs=True,
)

app = FastAPI(title="Debate Arguments API", version="2.0.0")

_embedding_model = None

def get_embedding_model() -> SentenceTransformer:
    global _embedding_model
    if _embedding_model is None:
        _embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
    return _embedding_model


# ---------------------------------------------------------------------------
# Pydantic models — existing (shapes unchanged for backward compat)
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
    match_type: str = "exact"   # new, additive field — "exact" or "fuzzy"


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
# Pydantic models — new (Phase 2)
# ---------------------------------------------------------------------------

class TopicClusterArgOut(BaseModel):
    id: str
    topic: str
    claim: str
    premises: list[str]
    stance: str
    quality_signal: bool
    votes_normalized: float
    argument_cluster_id: int
    cluster_quality_max: float
    cluster_quality_avg: float
    cluster_delta_fraction: float
    cluster_member_count: int


class TopicClusterResponse(BaseModel):
    query_topic: str
    topic_cluster_id: int
    quality_aggregation: str   # "max" or "avg"
    argument_count: int
    arguments: list[TopicClusterArgOut]


class GranularSimilarityRequest(BaseModel):
    argument: str = Field(default="", description="Full argument text (used for combined-vector query)")
    claim: str    = Field(default="", description="Claim text only — used for claim-level scoring")
    premises: list[str] = Field(default=[], description="Premise strings — used for premise-level scoring")
    top_n: int = Field(default=5, ge=1, le=50)
    quality_only: bool = Field(default=False)
    min_score: float   = Field(default=0.0, ge=0.0, le=2.0,
                               description="Applied to overall_score; suggested: 1.4")


class GranularMatchOut(BaseModel):
    id: str
    topic: str
    claim: str
    premises: list[str]
    stance: str
    quality_signal: bool
    overall_score: float
    claim_score: float | None       = None   # None if no claim was provided
    best_premise_score: float | None = None  # None if no premises were provided
    premise_scores: list[float]     = []
    topic_cluster_id: int | None    = None
    argument_cluster_id: int | None = None
    cluster_quality_max: float | None = None
    cluster_quality_avg: float | None = None
    cluster_member_count: int | None  = None


class GranularSimilarityResponse(BaseModel):
    query_argument: str
    results: list[GranularMatchOut]
    count: int


class TopicClusterStatsResponse(BaseModel):
    cluster_id: int
    argument_count: int
    avg_quality_signal: float
    avg_votes_normalized: float
    stance_distribution: dict[str, int]
    topics: list[str]


# ---------------------------------------------------------------------------
# Helpers — existing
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
# Helpers — new
# ---------------------------------------------------------------------------

def _cosine_dot(a: list, b: list) -> float:
    """Dot product of two L2-normalised float-list vectors (= cosine similarity)."""
    return float(np.dot(a, b))


def _es_search(query: dict) -> list[dict]:
    """Run an ES search and return hits, raising HTTPException on failure."""
    try:
        resp = es.search(index=INDEX_NAME, body=query)
    except NotFoundError:
        raise HTTPException(status_code=404, detail=f"Index '{INDEX_NAME}' not found.")
    except ESConnectionError as exc:
        raise HTTPException(status_code=503, detail=f"Elasticsearch unavailable: {exc}")
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Search failed: {exc}")
    return resp["hits"]["hits"]


def _script_score_query(query_vector: list, inner_query: dict, size: int) -> dict:
    return {
        "query": {
            "script_score": {
                "query": inner_query,
                "script": {
                    "source": "cosineSimilarity(params.qv, 'embedding') + 1.0",
                    "params": {"qv": query_vector},
                },
            }
        },
        "size": size,
    }


# ---------------------------------------------------------------------------
# Endpoints — existing (unchanged)
# ---------------------------------------------------------------------------

@app.get("/health", response_model=HealthResponse)
def health():
    return {"status": "ok"}


@app.get("/arguments", response_model=ArgumentsResponse)
def get_arguments(
    topic: str = Query(..., min_length=1, description="Topic to search for"),
    fuzzy: bool = Query(
        default=False,
        description=(
            "If true and exact match returns 0 results, fall back to full-text search "
            "on topic_text.  Default false — preserves existing exact-match behaviour."
        ),
    ),
):
    # Exact path (existing behaviour — always tried first)
    exact_query = {"query": {"term": {"topic": topic}}, "size": 100}
    try:
        resp = es.search(index=INDEX_NAME, body=exact_query)
    except NotFoundError:
        raise HTTPException(status_code=404, detail=f"Index '{INDEX_NAME}' not found.")
    except ESConnectionError as exc:
        raise HTTPException(status_code=503, detail=f"Elasticsearch unavailable: {exc}")
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Search failed: {exc}")

    hits = resp["hits"]["hits"]
    match_type = "exact"

    # Fuzzy fallback (opt-in via ?fuzzy=true)
    if not hits and fuzzy:
        fuzzy_query = {
            "query": {"match": {"topic_text": {"query": topic, "fuzziness": "AUTO"}}},
            "size": 100,
        }
        try:
            resp2 = es.search(index=INDEX_NAME, body=fuzzy_query)
            hits = resp2["hits"]["hits"]
            match_type = "fuzzy"
        except Exception:
            pass  # silently return empty if fuzzy also fails

    arguments = [_hit_to_argument(h) for h in hits]
    return ArgumentsResponse(
        topic=topic,
        count=len(arguments),
        arguments=arguments,
        match_type=match_type,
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
    hits = _es_search(query)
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
    query = _script_score_query(query_vector, inner_query, body.top_n)

    hits = _es_search(query)
    similar = [_hit_to_similar(h) for h in hits]

    if body.min_score > 0.0:
        similar = [a for a in similar if a.similarity_score >= body.min_score]

    return SimilarityResponse(
        query_argument=body.argument[:100],
        similar_arguments=similar,
        count=len(similar),
    )


# ---------------------------------------------------------------------------
# Endpoints — new (Phase 2)
# ---------------------------------------------------------------------------

@app.get("/topic-cluster", response_model=TopicClusterResponse)
def topic_cluster(
    topic: str = Query(..., min_length=1, description="Debate topic text (exact or paraphrase)"),
    quality_aggregation: str = Query(
        default="max",
        description="Sort cluster by 'max' or 'avg' votes_normalized of each argument cluster",
        pattern="^(max|avg)$",
    ),
):
    """
    Given a debate topic (exact string or a paraphrase), return all reference arguments
    in the same topic cluster.  Uses the pre-computed topic_cluster_id so cluster
    membership is determined offline — no cluster computation at query time.

    Algorithm: embed the query topic, script_score against the combined 'embedding'
    field to find the nearest indexed argument, read its topic_cluster_id, then
    fetch all docs sharing that cluster ID.  For noise topics (cluster_id=-1),
    falls back to exact-topic term filtering.
    """
    model = get_embedding_model()
    topic_vec = model.encode(topic, normalize_embeddings=True).tolist()

    # Primary probe: BM25 on topic_text — matches topic word tokens directly,
    # which is more reliable than embedding probe for identifying the right topic cluster.
    bm25_probe = {
        "query": {"match": {"topic_text": {"query": topic, "fuzziness": "AUTO"}}},
        "size": 1,
        "_source": ["topic_cluster_id", "topic"],
    }
    bm25_hits = _es_search(bm25_probe)

    if bm25_hits:
        probe_src = bm25_hits[0]["_source"]
    else:
        # Fallback: embedding probe (semantic similarity on combined argument vectors)
        embed_probe = _script_score_query(topic_vec, {"match_all": {}}, size=1)
        embed_probe["_source"] = ["topic_cluster_id", "topic"]
        embed_hits = _es_search(embed_probe)
        if not embed_hits:
            raise HTTPException(status_code=404, detail="No arguments found in index.")
        probe_src = embed_hits[0]["_source"]

    cluster_id  = probe_src.get("topic_cluster_id", -1)
    matched_topic = probe_src.get("topic", topic)

    # Retrieve the full cluster
    if cluster_id == -1:
        # Noise topic: return just this topic's arguments (no cross-topic mixing)
        cluster_filter: dict = {"term": {"topic": matched_topic}}
    else:
        cluster_filter = {"term": {"topic_cluster_id": cluster_id}}

    cluster_hits = _es_search({"query": cluster_filter, "size": 500})

    args: list[TopicClusterArgOut] = []
    for h in cluster_hits:
        src = h["_source"]
        args.append(TopicClusterArgOut(
            id=src.get("id", h["_id"]),
            topic=src.get("topic", ""),
            claim=src.get("claim", ""),
            premises=src.get("premises") or [],
            stance=src.get("stance", ""),
            quality_signal=bool(src.get("quality_signal", False)),
            votes_normalized=float(src.get("votes_normalized", 0.0)),
            argument_cluster_id=int(src.get("argument_cluster_id", -1)),
            cluster_quality_max=float(src.get("cluster_quality_max", 0.0)),
            cluster_quality_avg=float(src.get("cluster_quality_avg", 0.0)),
            cluster_delta_fraction=float(src.get("cluster_delta_fraction", 0.0)),
            cluster_member_count=int(src.get("cluster_member_count", 0)),
        ))

    if quality_aggregation == "max":
        args.sort(key=lambda a: a.cluster_quality_max, reverse=True)
    else:
        args.sort(key=lambda a: a.cluster_quality_avg, reverse=True)

    return TopicClusterResponse(
        query_topic=topic,
        topic_cluster_id=cluster_id,
        quality_aggregation=quality_aggregation,
        argument_count=len(args),
        arguments=args,
    )


@app.post("/granular-similarity", response_model=GranularSimilarityResponse)
def granular_similarity(body: GranularSimilarityRequest):
    """
    Extended similarity search that returns match scores at three granularities:
      overall_score      — combined claim+premises vector (same as /semantic-search)
      claim_score        — claim-only vector vs reference claim_embedding
      premise_scores     — per-query-premise best match against reference premise_embeddings

    Approach (ES 7.x compatible): retrieve top-K candidates by combined embedding,
    then compute claim/premise scores in Python from stored vectors (retrieve-and-rerank).
    No nested ANN queries needed — works on any ES version.

    Provide at least one of: argument, claim, or premises.
    """
    if not body.argument and not body.claim and not body.premises:
        raise HTTPException(status_code=400, detail="Provide at least one of: argument, claim, premises.")

    model = get_embedding_model()

    # Text used for the ES candidate retrieval query
    combined_text = body.argument or (body.claim + " " + " ".join(body.premises)).strip()
    combined_vec  = model.encode(combined_text, normalize_embeddings=True)

    claim_vec: np.ndarray | None = None
    if body.claim or body.argument:
        claim_text = body.claim or body.argument
        claim_vec  = model.encode(claim_text, normalize_embeddings=True)

    premise_vecs: list[np.ndarray] = []
    if body.premises:
        premise_vecs = list(model.encode(body.premises, normalize_embeddings=True))

    inner_query = {"term": {"quality_signal": True}} if body.quality_only else {"match_all": {}}
    # Retrieve more candidates than top_n so reranking has enough to work with
    es_query = _script_score_query(combined_vec.tolist(), inner_query, size=min(body.top_n * 5, 200))

    hits = _es_search(es_query)

    results: list[GranularMatchOut] = []
    for h in hits:
        src = h["_source"]
        overall_score = round(float(h["_score"]), 4)

        if body.min_score > 0.0 and overall_score < body.min_score:
            continue

        # Claim-level score: dot product on normalised vectors → cosine similarity + 1
        claim_score: float | None = None
        if claim_vec is not None:
            ref_cv = src.get("claim_embedding")
            if ref_cv:
                claim_score = round(_cosine_dot(claim_vec.tolist(), ref_cv) + 1.0, 4)

        # Premise-level scores: for each query premise, best match across reference premises
        premise_scores: list[float] = []
        if premise_vecs:
            ref_pvecs: list[list] = src.get("premise_embeddings") or []
            for qp in premise_vecs:
                if ref_pvecs:
                    best = max(_cosine_dot(qp.tolist(), rp) for rp in ref_pvecs)
                else:
                    best = 0.0
                premise_scores.append(round(best + 1.0, 4))

        best_premise_score = max(premise_scores) if premise_scores else None

        results.append(GranularMatchOut(
            id=src.get("id", h["_id"]),
            topic=src.get("topic", ""),
            claim=src.get("claim", ""),
            premises=src.get("premises") or [],
            stance=src.get("stance", ""),
            quality_signal=bool(src.get("quality_signal", False)),
            overall_score=overall_score,
            claim_score=claim_score,
            best_premise_score=best_premise_score,
            premise_scores=premise_scores,
            topic_cluster_id=src.get("topic_cluster_id"),
            argument_cluster_id=src.get("argument_cluster_id"),
            cluster_quality_max=src.get("cluster_quality_max"),
            cluster_quality_avg=src.get("cluster_quality_avg"),
            cluster_member_count=src.get("cluster_member_count"),
        ))

    results.sort(key=lambda r: r.overall_score, reverse=True)
    results = results[: body.top_n]

    return GranularSimilarityResponse(
        query_argument=(body.argument or body.claim)[:100],
        results=results,
        count=len(results),
    )


@app.get("/topic-cluster-stats/{cluster_id}", response_model=TopicClusterStatsResponse)
def topic_cluster_stats(cluster_id: int):
    """
    Per-topic-cluster statistics: argument count, quality averages, stance distribution,
    and the unique topic strings that belong to this cluster.
    """
    query = {
        "query": {"term": {"topic_cluster_id": cluster_id}},
        "size": 500,
        "_source": ["quality_signal", "votes_normalized", "stance", "topic"],
    }
    hits = _es_search(query)

    if not hits:
        raise HTTPException(status_code=404, detail=f"Cluster {cluster_id} not found.")

    quality_signals   = [bool(h["_source"].get("quality_signal", False)) for h in hits]
    votes             = [float(h["_source"].get("votes_normalized", 0.0)) for h in hits]
    stances           = [h["_source"].get("stance", "nuanced") for h in hits]
    topics            = sorted({h["_source"].get("topic", "") for h in hits})

    stance_distribution: dict[str, int] = {}
    for s in stances:
        stance_distribution[s] = stance_distribution.get(s, 0) + 1

    n = len(hits)
    return TopicClusterStatsResponse(
        cluster_id=cluster_id,
        argument_count=n,
        avg_quality_signal=round(sum(quality_signals) / n, 4),
        avg_votes_normalized=round(sum(votes) / n, 4),
        stance_distribution=stance_distribution,
        topics=topics,
    )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=False)
