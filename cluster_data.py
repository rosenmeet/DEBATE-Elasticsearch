#!/usr/bin/env python3
"""
Offline clustering pass: assign topic_cluster_id and argument_cluster_id to every argument,
then compute per-argument-cluster quality aggregates.

Run AFTER generate_embeddings.py, BEFORE index_data.py.

Algorithm choices
-----------------
Topic clustering  — HDBSCAN on per-topic centroids (mean of each topic's argument vectors).
  Using centroids rather than raw topic-string embeddings better reflects the semantic
  content of what arguments actually discuss (not just how the title is worded).
  HDBSCAN autodiscovers the cluster count and labels outlier topics as -1 (noise),
  which is appropriate for ~435 topics with non-uniform density.

Argument clustering — AgglomerativeClustering (average linkage, cosine distance) with a
  distance_threshold instead of a fixed n_clusters.  Agglomerative is preferred here over
  HDBSCAN because it always assigns every document (no noise=-1), which guarantees
  complete quality aggregation over every argument in the corpus.

  Noise topics (topic_cluster_id=-1) are clustered per individual topic so that
  semantically unrelated topics are never mixed in the same argument cluster.

Install (if sklearn <1.3 is installed):  pip install hdbscan
Run: python cluster_data.py [--topic-min-cluster-size 3] [--arg-distance-threshold 0.35]
"""

import argparse
import json
import logging
from collections import defaultdict
from pathlib import Path

import numpy as np

try:
    from sklearn.cluster import HDBSCAN
except ImportError:
    try:
        from hdbscan import HDBSCAN  # type: ignore
    except ImportError:
        raise ImportError(
            "HDBSCAN not found. Install scikit-learn>=1.3  or  pip install hdbscan"
        )

from sklearn.cluster import AgglomerativeClustering

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

INPUT_FILE = "arguments_with_embeddings.json"


# ---------------------------------------------------------------------------
# Clustering helpers
# ---------------------------------------------------------------------------

def cluster_topics(
    topic_centroids: dict[str, list],
    min_cluster_size: int,
    min_samples: int,
) -> dict[str, int]:
    """Return topic_str -> cluster_id (-1 = noise)."""
    topics  = list(topic_centroids.keys())
    matrix  = np.array([topic_centroids[t] for t in topics], dtype=np.float32)
    labels  = HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=min_samples,
        metric="euclidean",   # L2 on already-normalised vectors ≈ angular distance
        cluster_selection_method="eom",
    ).fit_predict(matrix)
    return {t: int(lbl) for t, lbl in zip(topics, labels)}


def cluster_arguments(embeddings: list[list], distance_threshold: float) -> list[int]:
    """
    Return an integer label for each embedding (0-indexed within this call).
    All vectors are expected to be L2-normalised so that cosine distance = 1 - dot.
    """
    n = len(embeddings)
    if n == 1:
        return [0]
    if n == 2:
        cos_sim = float(np.dot(embeddings[0], embeddings[1]))
        return [0, 0] if cos_sim >= (1.0 - distance_threshold) else [0, 1]

    matrix = np.array(embeddings, dtype=np.float32)
    labels = AgglomerativeClustering(
        n_clusters=None,
        metric="cosine",
        linkage="average",
        distance_threshold=distance_threshold,
    ).fit_predict(matrix)
    return labels.tolist()


def assign_argument_clusters(
    docs: list[dict],
    doc_indices: list[int],
    global_counter: int,
    distance_threshold: float,
) -> int:
    """
    Cluster the given subset of docs, assign argument_cluster_id, return updated counter.
    """
    embeddings = [docs[i]["embedding"] for i in doc_indices]
    local_labels = cluster_arguments(embeddings, distance_threshold)

    unique_local = sorted(set(local_labels))
    local_to_global = {lbl: global_counter + rank for rank, lbl in enumerate(unique_local)}
    global_counter += len(unique_local)

    for doc_idx, local_lbl in zip(doc_indices, local_labels):
        docs[doc_idx]["argument_cluster_id"] = local_to_global[local_lbl]

    return global_counter


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Cluster topics and arguments offline")
    parser.add_argument(
        "--topic-min-cluster-size", type=int, default=3,
        help="HDBSCAN min_cluster_size for topic clustering (default: 3)",
    )
    parser.add_argument(
        "--topic-min-samples", type=int, default=2,
        help="HDBSCAN min_samples for topic clustering (default: 2)",
    )
    parser.add_argument(
        "--arg-distance-threshold", type=float, default=0.35,
        help=(
            "AgglomerativeClustering distance_threshold for argument clustering "
            "(cosine distance, default: 0.35 → cosine similarity >= 0.65 stays together)"
        ),
    )
    parser.add_argument(
        "--input", default=INPUT_FILE,
        help=f"Input/output JSON file (updated in-place, default: {INPUT_FILE})",
    )
    cfg = parser.parse_args()

    log.info("Loading %s ...", cfg.input)
    with open(cfg.input, encoding="utf-8") as f:
        docs = json.load(f)
    log.info("Loaded %d documents", len(docs))

    # ------------------------------------------------------------------ #
    # 1. Per-topic centroids
    # ------------------------------------------------------------------ #
    topic_emb_lists: dict[str, list] = defaultdict(list)
    for doc in docs:
        emb = doc.get("embedding")
        if emb:
            topic_emb_lists[doc["topic"]].append(emb)

    topic_centroids: dict[str, list] = {
        t: np.mean(embs, axis=0).tolist()
        for t, embs in topic_emb_lists.items()
    }
    log.info("Computed centroids for %d unique topics", len(topic_centroids))

    # ------------------------------------------------------------------ #
    # 2. Topic clustering (HDBSCAN)
    # ------------------------------------------------------------------ #
    log.info(
        "Running HDBSCAN (min_cluster_size=%d, min_samples=%d)...",
        cfg.topic_min_cluster_size, cfg.topic_min_samples,
    )
    topic_to_cluster = cluster_topics(
        topic_centroids, cfg.topic_min_cluster_size, cfg.topic_min_samples,
    )
    n_topic_clusters = len({v for v in topic_to_cluster.values() if v >= 0})
    n_noise_topics   = sum(1 for v in topic_to_cluster.values() if v < 0)
    log.info(
        "Topic clusters: %d  |  Noise topics (cluster_id=-1): %d",
        n_topic_clusters, n_noise_topics,
    )

    for doc in docs:
        doc["topic_cluster_id"] = topic_to_cluster.get(doc["topic"], -1)

    # ------------------------------------------------------------------ #
    # 3. Argument clustering within each topic cluster
    # ------------------------------------------------------------------ #
    log.info(
        "Running argument clustering (distance_threshold=%.2f)...",
        cfg.arg_distance_threshold,
    )

    by_topic_cluster: dict[int, list[int]] = defaultdict(list)
    for i, doc in enumerate(docs):
        by_topic_cluster[doc["topic_cluster_id"]].append(i)

    global_arg_counter = 0

    for tc_id, doc_indices in sorted(by_topic_cluster.items()):
        if tc_id == -1:
            # Noise topics: cluster each original topic independently so that
            # semantically unrelated topics are never placed in the same arg cluster.
            subtopic: dict[str, list[int]] = defaultdict(list)
            for idx in doc_indices:
                subtopic[docs[idx]["topic"]].append(idx)
            for group_indices in subtopic.values():
                global_arg_counter = assign_argument_clusters(
                    docs, group_indices, global_arg_counter, cfg.arg_distance_threshold,
                )
        else:
            global_arg_counter = assign_argument_clusters(
                docs, doc_indices, global_arg_counter, cfg.arg_distance_threshold,
            )

    log.info("Total argument clusters assigned: %d", global_arg_counter)

    # ------------------------------------------------------------------ #
    # 4. Per-argument-cluster quality aggregates
    # ------------------------------------------------------------------ #
    log.info("Computing per-cluster quality aggregates...")
    by_arg_cluster: dict[int, list[dict]] = defaultdict(list)
    for doc in docs:
        by_arg_cluster[doc["argument_cluster_id"]].append(doc)

    for cluster_docs in by_arg_cluster.values():
        votes  = [d.get("votes_normalized", 0.0) for d in cluster_docs]
        deltas = [1 if d.get("quality_signal") else 0 for d in cluster_docs]

        quality_max     = float(max(votes))
        quality_avg     = float(sum(votes) / len(votes))
        delta_fraction  = float(sum(deltas) / len(deltas))
        member_count    = len(cluster_docs)

        for doc in cluster_docs:
            doc["cluster_quality_max"]    = quality_max
            doc["cluster_quality_avg"]    = quality_avg
            doc["cluster_delta_fraction"] = delta_fraction
            doc["cluster_member_count"]   = member_count

    # ------------------------------------------------------------------ #
    # 5. Save (atomic replace)
    # ------------------------------------------------------------------ #
    tmp = cfg.input + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(docs, f, indent=2)
    Path(tmp).replace(cfg.input)
    log.info("Saved -> %s", cfg.input)

    # Summary
    cluster_sizes = [len(v) for v in by_arg_cluster.values()]
    log.info(
        "Argument cluster sizes — min: %d  max: %d  mean: %.1f",
        min(cluster_sizes), max(cluster_sizes), sum(cluster_sizes) / len(cluster_sizes),
    )
    log.info("Next: python setup.py --recreate && python index_data.py")


if __name__ == "__main__":
    main()
