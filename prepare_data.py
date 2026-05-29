#!/usr/bin/env python3
"""
Smart CMV parser with quality filters.
"""
import requests
import bz2
import json
import re

URL = "https://zenodo.org/records/3778298/files/threads.jsonl.bz2?download=1"
MAX_THREADS = 500
OUTPUT = "arguments_sample.json"

# Heuristic filters
SKIP_PHRASES = [
    "Submission Rule",
    "has been removed",
    "your submission has been",
    "[deleted]",
    "[removed]",
    "u/DeltaBot",
    "Confirmed: 1 delta",
    "Hello, users of CMV!",
]

STANCE_KEYWORDS = {
    "for": ["i agree", "you're right", "good point", "exactly", "i support"],
    "against": ["i disagree", "i don't agree", "however", "but ", "wrong", "no,"],
    "nuanced": ["it depends", "both sides", "partially", "to some extent"],
}


def is_quality_argument(text):
    """Filter out non-arguments (mod messages, deletions, etc.)"""
    if len(text.strip()) < 50:
        return False
    text_lower = text.lower()
    for phrase in SKIP_PHRASES:
        if phrase.lower() in text_lower:
            return False
    # Skip if mostly URLs
    if text.count("http") > 2:
        return False
    return True


def extract_claim(text):
    """Get first complete sentence as claim."""
    # Clean markdown
    text = re.sub(r'\*+', '', text)
    text = re.sub(r'&gt;.*?\n', '', text)  # Remove quoted text
    text = re.sub(r'\n+', ' ', text).strip()
    
    # Split into sentences
    sentences = re.split(r'(?<=[.!?])\s+', text)
    if not sentences:
        return text[:200]
    
    # Take first sentence; if too short, combine with next
    claim = sentences[0]
    if len(claim) < 50 and len(sentences) > 1:
        claim = f"{claim} {sentences[1]}"
    
    return claim[:300]  # Cap at 300 chars


def detect_stance(text):
    """Simple stance detection from keywords."""
    text_lower = text.lower()
    scores = {"for": 0, "against": 0, "nuanced": 0}
    for stance, keywords in STANCE_KEYWORDS.items():
        for keyword in keywords:
            scores[stance] += text_lower.count(keyword)
    
    if max(scores.values()) == 0:
        return "nuanced"
    return max(scores, key=scores.get)


print(f"Streaming {URL} ...")
print(f"(Will process first {MAX_THREADS} threads)")

arguments = []
thread_count = 0
skipped = 0

try:
    with requests.get(URL, stream=True, timeout=300) as r:
        r.raise_for_status()
        decompressor = bz2.BZ2Decompressor()
        buffer = b""
        
        for chunk in r.iter_content(chunk_size=8192):
            if not chunk:
                continue
            try:
                buffer += decompressor.decompress(chunk)
            except Exception:
                break
            
            while b"\n" in buffer:
                line, buffer = buffer.split(b"\n", 1)
                if not line.strip():
                    continue
                
                try:
                    thread = json.loads(line.decode("utf-8"))
                except json.JSONDecodeError:
                    continue
                
                topic = thread.get("title", "unknown")
                comments = thread.get("comments", [])
                
                for idx, comment in enumerate(comments):
                    body = comment.get("body", "").strip()
                    
                    # Quality filter
                    if not is_quality_argument(body):
                        skipped += 1
                        continue
                    
                    arg_id = f"cmv_{thread_count}_{idx}"
                    arguments.append({
                        "topic": topic,
                        "id": arg_id,
                        "responds_to": comment.get("parent_id"),
                        "claim": extract_claim(body),
                        "premises": [],  # Will fill with LLM later
                        "argument": body[:2000],  # Cap argument length
                        "stance": detect_stance(body),
                        "quality_signal": bool(comment.get("delta", False)),
                        "votes_normalized": float(comment.get("score", 0)) / 100.0,
                    })
                
                thread_count += 1
                if thread_count >= MAX_THREADS:
                    break
            
            if thread_count >= MAX_THREADS:
                break

    print(f"✓ Processed {thread_count} threads")
    print(f"✓ Extracted {len(arguments)} quality arguments")
    print(f"  Skipped {skipped} low-quality entries")
    
    with open(OUTPUT, "w") as f:
        json.dump(arguments, f, indent=2)
    
    print(f"  Saved to: {OUTPUT}")
    
    if arguments:
        print(f"\nSample argument:")
        print(json.dumps(arguments[0], indent=2))

except Exception as e:
    print(f"✗ Error: {e}")
