from dotenv import load_dotenv
from elasticsearch import Elasticsearch
import argparse
import os

load_dotenv()

ES_HOST    = os.getenv("ELASTICSEARCH_HOST")
ES_USER    = os.getenv("ELASTICSEARCH_USER")
ES_PASSWORD = os.getenv("ELASTICSEARCH_PASSWORD")
INDEX_NAME = os.getenv("INDEX_NAME")

INDEX_MAPPING = {
    "settings": {
        "number_of_shards": 2,
        "number_of_replicas": 2,
    },
    "mappings": {
        "properties": {
            # --- existing fields (unchanged) ---
            "topic":            {"type": "keyword"},
            "id":               {"type": "keyword"},
            "claim":            {"type": "text"},
            "premises":         {"type": "text"},
            "argument":         {"type": "text"},
            "stance":           {"type": "keyword"},
            "quality_signal":   {"type": "boolean"},
            "votes_normalized": {"type": "float"},
            # combined claim+premises vector — kept as-is for backward compat
            "embedding": {
                "type":       "dense_vector",
                "dims":       384,
                "index":      True,
                "similarity": "cosine",
            },

            # --- new fields: granular embeddings ---
            # full-text copy of topic for fuzzy match queries (exact keyword in 'topic')
            "topic_text": {"type": "text"},
            # claim-only vector; used via script_score in ES 7.x (no index:true needed)
            "claim_embedding": {
                "type": "dense_vector",
                "dims": 384,
            },
            # one vector per premise, stored as raw float lists in _source;
            # not indexed by ES 7.x (nested dense_vector ANN requires ES 8.0+);
            # similarity computed in Python at query time (retrieve-and-rerank)
            "premise_embeddings": {
                "type":    "object",
                "enabled": False,
            },

            # --- new fields: clustering ---
            "topic_cluster_id":       {"type": "integer"},
            "argument_cluster_id":    {"type": "integer"},
            "cluster_quality_max":    {"type": "float"},
            "cluster_quality_avg":    {"type": "float"},
            "cluster_delta_fraction": {"type": "float"},
            "cluster_member_count":   {"type": "integer"},
        }
    },
}


def main():
    parser = argparse.ArgumentParser(description="Create or recreate the Elasticsearch index")
    parser.add_argument(
        "--recreate",
        action="store_true",
        help="Delete the existing index and recreate it (required when mapping changes)",
    )
    args = parser.parse_args()

    try:
        es = Elasticsearch(
            ES_HOST,
            basic_auth=(ES_USER, ES_PASSWORD),
            verify_certs=True,
        )
        es.info()
        print("✓ Connected to Elasticsearch!")
    except Exception as e:
        print(f"✗ Failed to connect to Elasticsearch: {e}")
        return

    if es.indices.exists(index=INDEX_NAME):
        if args.recreate:
            es.indices.delete(index=INDEX_NAME)
            print(f"  Deleted existing index '{INDEX_NAME}'")
        else:
            print(f"Index '{INDEX_NAME}' already exists. Use --recreate to drop and rebuild.")
            return

    try:
        es.indices.create(index=INDEX_NAME, body=INDEX_MAPPING)
        print(f"✓ Created index '{INDEX_NAME}' with dense_vector mapping (384 dims)")
    except Exception as e:
        print(f"✗ Failed to create index: {e}")


if __name__ == "__main__":
    main()
