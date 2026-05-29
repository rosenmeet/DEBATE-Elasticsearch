#!/usr/bin/env python3
"""
Enrich ALL CMV arguments via Ollama on the Webis SLURM cluster.

Workflow:
  1. Start Ollama on a GPU node (see TEAM_LOGIC_HANDOFF.md)
  2. Note the gammaweb hostname, e.g. gammaweb05
  3. python enrich_with_llm.py --url http://gammaweb05.medien.uni-weimar.de:11437 --model llama3.1:8b
  4. Safe to kill and resume — already-enriched args are skipped automatically.
"""

import argparse
import json
import logging
import time
from pathlib import Path

import ollama

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

CHECKPOINT_EVERY = 50

PROMPT_TEMPLATE = """\
You are an argument analyst. Given a Reddit comment from r/changemyview, extract structured argument data.

Debate topic (original post): {topic}

Comment text:
{argument}

Extract:
1. claim  — the single strongest assertion the commenter makes (one clear sentence, max 200 chars)
2. premises — up to 4 supporting reasons or pieces of evidence (each one sentence)
3. stance — exactly one of: "for" (supports the OP's view), "against" (challenges it), "nuanced" (partially agrees or adds conditions)

Rules:
- Write claim and premises in your own words if the original is unclear.
- If the comment is too short to identify premises, return an empty list.
- Return ONLY valid JSON — no explanation, no markdown fences.

{{
  "claim": "...",
  "premises": ["...", "..."],
  "stance": "for" | "against" | "nuanced"
}}"""


def build_prompt(arg: dict) -> str:
    return PROMPT_TEMPLATE.format(
        topic=arg["topic"][:200],
        argument=arg["argument"][:1500],
    )


def parse_response(text: str) -> dict | None:
    if not text:
        return None
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1:
        return None
    try:
        return json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None


def enrich_one(client: ollama.Client, model: str, arg: dict) -> dict:
    result = dict(arg)
    try:
        resp = client.generate(
            model=model,
            prompt=build_prompt(arg),
            options={"temperature": 0.1, "num_predict": 512},
        )
        parsed = parse_response(resp.get("response", ""))
        if parsed:
            result["claim"] = parsed.get("claim", arg["claim"])[:300]
            result["premises"] = parsed.get("premises", [])[:4]
            new_stance = parsed.get("stance", "").lower()
            if new_stance in ("for", "against", "nuanced"):
                result["stance"] = new_stance
            result["llm_processed"] = True
        else:
            result["llm_processed"] = False
    except Exception as exc:
        log.warning("  arg %s failed: %s", arg["id"], exc)
        result["llm_processed"] = False
    return result


def save(path: str, data: list) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(data, f, indent=2)
    Path(tmp).replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Enrich CMV arguments with Ollama")
    parser.add_argument(
        "--url",
        default="http://gammaweb05.medien.uni-weimar.de:11437",
        help="Ollama server URL (check hostname after srun)",
    )
    parser.add_argument("--model", default="llama3.1:8b", help="Ollama model name")
    parser.add_argument("--input", default="arguments_sample.json")
    parser.add_argument("--output", default="arguments_enriched.json")
    args = parser.parse_args()

    log.info("Ollama server : %s", args.url)
    log.info("Model         : %s", args.model)
    log.info("Input         : %s", args.input)
    log.info("Output        : %s", args.output)

    # Load all arguments
    with open(args.input) as f:
        all_args = json.load(f)
    log.info("Total arguments in input: %d", len(all_args))

    # Resume: load existing output and skip already-processed IDs
    if Path(args.output).exists():
        with open(args.output) as f:
            enriched = json.load(f)
        done_ids = {a["id"] for a in enriched}
        log.info("Resuming — %d already done, %d remaining", len(done_ids), len(all_args) - len(done_ids))
    else:
        enriched = []
        done_ids = set()

    remaining = [a for a in all_args if a["id"] not in done_ids]
    if not remaining:
        log.info("Nothing left to process.")
        return

    client = ollama.Client(host=args.url)

    # Verify server is reachable before starting
    try:
        client.list()
        log.info("Server reachable. Starting enrichment...")
    except Exception as exc:
        log.error("Cannot reach Ollama server: %s", exc)
        return

    start = time.time()
    success = 0

    for i, arg in enumerate(remaining):
        result = enrich_one(client, args.model, arg)
        enriched.append(result)
        if result["llm_processed"]:
            success += 1

        if (i + 1) % CHECKPOINT_EVERY == 0:
            save(args.output, enriched)
            elapsed = time.time() - start
            avg = elapsed / (i + 1)
            eta_min = (len(remaining) - i - 1) * avg / 60
            rate = success / (i + 1) * 100
            log.info(
                "[%d/%d] %.1fs/arg | ETA %.0fmin | success %.0f%%",
                len(enriched), len(all_args), avg, eta_min, rate,
            )

    save(args.output, enriched)
    total_min = (time.time() - start) / 60
    log.info("Done in %.1f min. Enriched %d/%d successfully.", total_min, success, len(remaining))
    log.info("Saved to %s", args.output)


if __name__ == "__main__":
    main()
