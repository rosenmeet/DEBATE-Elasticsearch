from dotenv import load_dotenv
from elasticsearch import Elasticsearch, ConnectionError as ESConnectionError
from elasticsearch.helpers import bulk, BulkIndexError
import json
import os

load_dotenv()

ES_HOST    = os.getenv("ELASTICSEARCH_HOST")
ES_USER    = os.getenv("ELASTICSEARCH_USER")
ES_PASSWORD = os.getenv("ELASTICSEARCH_PASSWORD")
INDEX_NAME = os.getenv("INDEX_NAME")

DATA_FILE  = "arguments_with_embeddings.json"


def load_documents(path: str) -> list:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def make_actions(documents: list, index: str):
    for doc in documents:
        yield {
            "_index": index,
            "_id":    doc.get("id"),
            "_source": doc,
        }


def main() -> None:
    # Load data
    try:
        documents = load_documents(DATA_FILE)
    except FileNotFoundError:
        print(f"✗ {DATA_FILE} not found — run prepare_data.py first.")
        return
    except json.JSONDecodeError as exc:
        print(f"✗ Could not parse {DATA_FILE}: {exc}")
        return

    if not documents:
        print("✗ No documents found in data file.")
        return

    # Connect
    try:
        es = Elasticsearch(
            ES_HOST,
            basic_auth=(ES_USER, ES_PASSWORD),
            verify_certs=True,
        )
        es.info()
    except ESConnectionError as exc:
        print(f"✗ Could not connect to Elasticsearch: {exc}")
        return
    except Exception as exc:
        print(f"✗ Elasticsearch error: {exc}")
        return

    # Bulk index
    try:
        success, errors = bulk(
            es,
            make_actions(documents, INDEX_NAME),
            raise_on_error=False,
            stats_only=False,
        )
    except BulkIndexError as exc:
        success = 0
        errors  = exc.errors
    except Exception as exc:
        print(f"✗ Bulk indexing failed: {exc}")
        return

    print(f"✓ Indexed {success} documents")

    if errors:
        print(f"  {len(errors)} error(s) encountered (showing first 3):")
        for err in errors[:3]:
            op   = next(iter(err))
            info = err[op]
            print(f"  - [{info.get('_id', '?')}] {info.get('error', {}).get('reason', err)}")


if __name__ == "__main__":
    main()
