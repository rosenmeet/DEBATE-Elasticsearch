#!/usr/bin/env python3
"""
Generate sentence embeddings for all arguments and save to arguments_with_embeddings.json.

Uses sentence-transformers (all-MiniLM-L6-v2, 384 dims).
Run AFTER fix_delta_signals.py.

Run: python generate_embeddings.py
Install: pip install sentence-transformers
"""

import json
import logging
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


def build_text(arg: dict) -> str:
    """Concatenate claim + premises into one string for embedding."""
    parts = [arg.get("claim", "").strip()]
    for p in arg.get("premises", []):
        if p:
            parts.append(p.strip())
    return " ".join(parts)


def main():
    log.info("Loading model: %s", MODEL_NAME)
    model = SentenceTransformer(MODEL_NAME)

    log.info("Loading %s ...", INPUT_FILE)
    with open(INPUT_FILE, encoding="utf-8") as f:
        args = json.load(f)
    log.info("Loaded %d arguments", len(args))

    texts = [build_text(a) for a in args]

    log.info("Generating embeddings (batch_size=%d)...", BATCH_SIZE)
    embeddings = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,  # cosine similarity = dot product after normalisation
    )

    for arg, emb in zip(args, embeddings):
        arg["embedding"] = emb.tolist()

    tmp = OUTPUT_FILE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(args, f, indent=2)
    Path(tmp).replace(OUTPUT_FILE)

    log.info("Saved -> %s  (embedding dims: %d)", OUTPUT_FILE, len(args[0]["embedding"]))


if __name__ == "__main__":
    main()
