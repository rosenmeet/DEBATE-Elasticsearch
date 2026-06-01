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
            "topic":            {"type": "keyword"},
            "id":               {"type": "keyword"},
            "claim":            {"type": "text"},
            "premises":         {"type": "text"},
            "argument":         {"type": "text"},
            "stance":           {"type": "keyword"},
            "quality_signal":   {"type": "boolean"},
            "votes_normalized": {"type": "float"},
            "embedding": {
                "type":       "dense_vector",
                "dims":       384,
                "index":      True,
                "similarity": "cosine",
            },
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
