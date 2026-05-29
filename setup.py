from dotenv import load_dotenv
from elasticsearch import Elasticsearch
import os

load_dotenv()

ES_HOST = os.getenv('ELASTICSEARCH_HOST')
ES_USER = os.getenv('ELASTICSEARCH_USER')
ES_PASSWORD = os.getenv('ELASTICSEARCH_PASSWORD')
INDEX_NAME = os.getenv('INDEX_NAME')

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
        }
    },
}


def main():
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

    try:
        if es.indices.exists(index=INDEX_NAME):
            print(f"Index '{INDEX_NAME}' already exists, skipping creation.")
        else:
            es.indices.create(index=INDEX_NAME, body=INDEX_MAPPING)
            print("✓ Created index!")
    except Exception as e:
        print(f"✗ Failed to create index: {e}")


if __name__ == "__main__":
    main()
