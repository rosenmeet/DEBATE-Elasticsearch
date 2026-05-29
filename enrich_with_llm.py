#!/usr/bin/env python3
"""
Enrich arguments using Ollama (phi3:mini) to extract:
- Better claim (full sentence main point)
- Premises (supporting reasons)
- Stance (for/against/nuanced based on argument)
"""
import json
import requests
import time
from pathlib import Path

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL = "phi3:mini"
INPUT_FILE = "arguments_top_quality.json"
OUTPUT_FILE = "arguments_enriched.json"

PROMPT_TEMPLATE = """Analyze this argument and extract structured information.

Topic of discussion: {topic}

Argument: {argument}

Extract:
1. claim: The single main assertion (one sentence)
2. premises: List of supporting reasons (max 4 items, each one sentence)
3. stance: "for", "against", or "nuanced" relative to the original post topic

Respond ONLY with valid JSON in this exact format:
{{
  "claim": "...",
  "premises": ["...", "..."],
  "stance": "..."
}}

JSON:"""


def call_ollama(prompt, retries=2):
    """Call Ollama API and return generated text."""
    for attempt in range(retries):
        try:
            response = requests.post(
                OLLAMA_URL,
                json={
                    "model": MODEL,
                    "prompt": prompt,
                    "stream": False,
                    "options": {
                        "temperature": 0.1,
                        "num_predict": 400,
                    }
                },
                timeout=60
            )
            response.raise_for_status()
            return response.json()["response"]
        except Exception as e:
            if attempt == retries - 1:
                print(f"  ⚠ API error: {e}")
                return None
            time.sleep(2)


def parse_llm_response(text):
    """Extract JSON from LLM response (may have extra text)."""
    if not text:
        return None
    
    # Find JSON block
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1:
        return None
    
    json_str = text[start:end + 1]
    try:
        return json.loads(json_str)
    except json.JSONDecodeError:
        return None


def enrich_argument(arg):
    """Process single argument with Ollama."""
    # Truncate argument to avoid context overflow
    argument_text = arg["argument"][:1500]
    
    prompt = PROMPT_TEMPLATE.format(
        topic=arg["topic"][:200],
        argument=argument_text
    )
    
    response = call_ollama(prompt)
    parsed = parse_llm_response(response)
    
    if parsed:
        # Update fields with LLM output
        arg["claim"] = parsed.get("claim", arg["claim"])[:300]
        arg["premises"] = parsed.get("premises", [])[:4]
        new_stance = parsed.get("stance", arg["stance"]).lower()
        if new_stance in ["for", "against", "nuanced"]:
            arg["stance"] = new_stance
        arg["llm_processed"] = True
    else:
        arg["llm_processed"] = False
    
    return arg


def main():
    print(f"Loading {INPUT_FILE}...")
    with open(INPUT_FILE, "r") as f:
        arguments = json.load(f)
    
    print(f"Processing {len(arguments)} arguments with {MODEL}...")
    print(f"Estimated time: {len(arguments) * 3 / 60:.1f} minutes")
    print()
    
    enriched = []
    start_time = time.time()
    
    for i, arg in enumerate(arguments):
        result = enrich_argument(arg)
        enriched.append(result)
        
        # Progress update every 10
        if (i + 1) % 10 == 0:
            elapsed = time.time() - start_time
            avg_time = elapsed / (i + 1)
            eta = (len(arguments) - i - 1) * avg_time
            success_rate = sum(1 for a in enriched if a.get("llm_processed")) / len(enriched) * 100
            print(f"  [{i+1}/{len(arguments)}] avg {avg_time:.1f}s/arg | ETA {eta/60:.1f}min | success {success_rate:.0f}%")
        
        # Save progress every 50 in case of crash
        if (i + 1) % 50 == 0:
            with open(OUTPUT_FILE, "w") as f:
                json.dump(enriched, f, indent=2)
    
    # Final save
    with open(OUTPUT_FILE, "w") as f:
        json.dump(enriched, f, indent=2)
    
    total_time = time.time() - start_time
    success = sum(1 for a in enriched if a.get("llm_processed"))
    
    print()
    print(f"✓ Done!")
    print(f"  Total time: {total_time/60:.1f} minutes")
    print(f"  Successfully enriched: {success}/{len(enriched)}")
    print(f"  Saved to: {OUTPUT_FILE}")
    
    if enriched:
        print(f"\nSample enriched argument:")
        sample = next((a for a in enriched if a.get("llm_processed")), enriched[0])
        print(json.dumps({
            "topic": sample["topic"][:80] + "...",
            "claim": sample["claim"],
            "premises": sample["premises"],
            "stance": sample["stance"]
        }, indent=2))


if __name__ == "__main__":
    main()
