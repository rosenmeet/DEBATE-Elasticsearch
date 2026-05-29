#!/usr/bin/env python3
"""
Update quality_signal in existing ES documents based on score.
score >= 3 means quality_signal=True (proxy for delta/persuasive).
"""
from dotenv import load_dotenv
from elasticsearch import Elasticsearch
from elasticsearch.helpers import scan, bulk
import os

load_dotenv()
es = Elasticsearch(
    os.getenv('ELASTICSEARCH_HOST'),
    basic_auth=(os.getenv('ELASTICSEARCH_USER'), os.getenv('ELASTICSEARCH_PASSWORD'))
)
INDEX = os.getenv('INDEX_NAME')

THRESHOLD = 3  # score >= 3 means quality

print(f"Scanning all documents in {INDEX}...")

updates = []
total = 0
will_be_quality = 0

for doc in scan(es, index=INDEX, query={"query": {"match_all": {}}}):
    total += 1
    src = doc['_source']
    score = src.get('votes_normalized', 0) * 100
    is_quality = score >= THRESHOLD
    
    if is_quality:
        will_be_quality += 1
    
    updates.append({
        "_op_type": "update",
        "_index": INDEX,
        "_id": doc['_id'],
        "doc": {"quality_signal": is_quality}
    })

print(f"Total documents: {total}")
print(f"Documents that will be marked quality (score >= {THRESHOLD}): {will_be_quality}")
print(f"Percentage: {will_be_quality/total*100:.1f}%")

print("\nBulk updating...")
success, errors = bulk(es, updates, chunk_size=500)
print(f"✓ Updated {success} documents")
if errors:
    print(f"⚠ {len(errors)} errors")

