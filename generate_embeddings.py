#!/usr/bin/env python3
"""
Generate sentence embeddings for all arguments and save to arguments_with_embeddings.json.

Produces three embedding types per document (all 384-dim, all-MiniLM-L6-v2, L2-normalised):
  embedding          — claim + all premises concatenated (existing, backward-compat)
  claim_embedding    — claim text only; used for claim-level similarity scoring
  premise_embeddings — list of vectors, one per premise; used for premise-level scoring
                       stored as raw float lists in _source (ES 7.x: no nested ANN support)

Also copies topic -> topic_text for full-text fuzzy search.

Run AFTER fix_delta_signals.py, BEFORE cluster_data.py.
"""

import json
import logging
from collections import defaultdict
from pathlib import Path

from sentence_transformers import SentenceTransformer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

MODEL_NAME  = "all-MiniLM-L6-v2"
INPUT_FILE  = "arguments_enriched.json"
OUTPUT_FILE = "arguments_with_embeddings.json"
BATCH_SIZE  = 64


def build_combined_text(arg: dict) -> str:
    """Concatenate claim + premises into one string (existing behaviour)."""
    parts = [arg.get("claim", "").strip()]
    for p in arg.get("premises", []):
        if p:
            parts.append(p.strip())
    return " ".join(filter(None, parts))


def main():
    log.info("Loading model: %s", MODEL_NAME)
    model = SentenceTransformer(MODEL_NAME)

    log.info("Loading %s ...", INPUT_FILE)
    with open(INPUT_FILE, encoding="utf-8") as f:
        args = json.load(f)
    log.info("Loaded %d arguments", len(args))

    # ------------------------------------------------------------------ #
    # 1. Combined embeddings (existing field — backward compatible)
    # ------------------------------------------------------------------ #
    combined_texts = [build_combined_text(a) for a in args]
    log.info("Generating combined embeddings (batch_size=%d)...", BATCH_SIZE)
    combined_embs = model.encode(
        combined_texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )

    # ------------------------------------------------------------------ #
    # 2. Claim-only embeddings
    # ------------------------------------------------------------------ #
    # Fall back to combined text if claim is empty (shouldn't happen after enrichment)
    claim_texts = [
        a.get("claim", "").strip() or combined_texts[i]
        for i, a in enumerate(args)
    ]
    log.info("Generating claim embeddings...")
    claim_embs = model.encode(
        claim_texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )

    # ------------------------------------------------------------------ #
    # 3. Per-premise embeddings
    #    Batch all premises across all docs into one encode() call,
    #    then re-group by document index.
    # ------------------------------------------------------------------ #
    log.info("Collecting premises for batch encoding...")
    premise_owners: list[int] = []   # doc index for each flat premise
    flat_premises:  list[str] = []

    for i, arg in enumerate(args):
        for p in arg.get("premises", []):
            if p and p.strip():
                premise_owners.append(i)
                flat_premises.append(p.strip())

    log.info("Total premise strings across corpus: %d", len(flat_premises))

    premise_embs_by_doc: list[list] = [[] for _ in args]
    if flat_premises:
        log.info("Generating premise embeddings...")
        flat_embs = model.encode(
            flat_premises,
            batch_size=BATCH_SIZE,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        for emb, doc_idx in zip(flat_embs, premise_owners):
            premise_embs_by_doc[doc_idx].append(emb.tolist())

    # ------------------------------------------------------------------ #
    # 4. Assemble and write
    # ------------------------------------------------------------------ #
    for i, arg in enumerate(args):
        arg["embedding"]          = combined_embs[i].tolist()
        arg["claim_embedding"]    = claim_embs[i].tolist()
        arg["premise_embeddings"] = premise_embs_by_doc[i]   # list of float lists
        arg["topic_text"]         = arg.get("topic", "")     # copy for full-text search

    tmp = OUTPUT_FILE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(args, f, indent=2)
    Path(tmp).replace(OUTPUT_FILE)

    total_premise_vecs = sum(len(a["premise_embeddings"]) for a in args)
    log.info(
        "Saved -> %s  |  combined: %d-dim  |  claims: %d  |  premise vectors: %d total",
        OUTPUT_FILE,
        len(args[0]["embedding"]),
        len(args),
        total_premise_vecs,
    )
    log.info("Next: python cluster_data.py")


if __name__ == "__main__":
    main()
