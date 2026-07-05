"""
Phase 4: full benchmark sweep across concurrency levels.

Runs concurrency 1, 2, 5, 10 automatically, saves structured JSON results
for plotting. Run for both q4 and q8 to get the comparison data.

Usage:
  # Terminal 1 — start server
  QUANTIZATION=q4 MODE=batched python -m phase2.server

  # Terminal 2 — run sweep
  python phase4/bench.py --quant q4
  python phase4/bench.py --quant q8   (after restarting server with QUANTIZATION=q8)
"""

import argparse
import asyncio
import json
import statistics
import time
from pathlib import Path

import httpx

BASE_URL = "http://localhost:8000"
RESULTS_DIR = Path(__file__).parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)

CONCURRENCY_LEVELS = [1, 2, 5, 10]
N_REQUESTS = 20

PROMPTS = [
    "What is the capital of France?",
    "Explain the difference between TCP and UDP in two sentences.",
    "What does HTTP stand for?",
    "Write a Python function to reverse a string.",
    "What is the time complexity of binary search and why?",
    "What year did World War II end?",
    "Explain what a hash table is in two sentences.",
    "What is the difference between a stack and a queue?",
    "What does DNS stand for and what does it do?",
    "Write a SQL query to count rows in a table called users.",
    "What is gradient descent?",
    "Explain the CAP theorem in one sentence.",
    "What is the difference between a process and a thread?",
    "What does ACID stand for in databases?",
    "Explain what an index is in a database.",
    "What is the difference between TCP and UDP?",
    "What is a deadlock and how do you prevent it?",
    "Explain what a foreign key is.",
    "What is the difference between REST and GraphQL?",
    "What is a race condition?",
]


def pct(values: list[float], p: int) -> float:
    if not values:
        return 0.0
    return round(sorted(values)[int(len(values) * p / 100)], 1)


async def send_one(client: httpx.AsyncClient, prompt: str) -> dict:
    t0 = time.perf_counter()
    try:
        r = await client.post(
            f"{BASE_URL}/v1/completions",
            json={"prompt": prompt, "max_tokens": 150},
            timeout=180.0,
        )
        elapsed = (time.perf_counter() - t0) * 1000
        data = r.json()
        data["client_total_ms"] = round(elapsed, 1)
        data["error"] = False
        return data
    except Exception as e:
        return {"error": True, "error_msg": str(e),
                "client_total_ms": round((time.perf_counter() - t0) * 1000, 1)}


async def run_level(concurrency: int, quant: str) -> dict:
    sem = asyncio.Semaphore(concurrency)
    prompts = [PROMPTS[i % len(PROMPTS)] for i in range(N_REQUESTS)]

    async def bounded(client, prompt):
        async with sem:
            return await send_one(client, prompt)

    t_wall = time.perf_counter()
    async with httpx.AsyncClient() as client:
        results = await asyncio.gather(*[bounded(client, p) for p in prompts])
    wall_sec = time.perf_counter() - t_wall

    ok = [r for r in results if not r.get("error")]
    errors = len(results) - len(ok)

    ttft       = [r["ttft_ms"] for r in ok]
    queue_wait = [r["queue_wait_ms"] for r in ok]
    total      = [r["client_total_ms"] for r in ok]
    tps        = [r["tokens_per_sec"] for r in ok]

    return {
        "quant":       quant,
        "concurrency": concurrency,
        "n_requests":  N_REQUESTS,
        "errors":      errors,
        "error_rate":  round(errors / N_REQUESTS, 3),
        "throughput_rps": round(N_REQUESTS / wall_sec, 3),
        "ttft":   {"p50": pct(ttft, 50), "p95": pct(ttft, 95), "p99": pct(ttft, 99)},
        "queue":  {"p50": pct(queue_wait, 50), "p95": pct(queue_wait, 95), "p99": pct(queue_wait, 99)},
        "total":  {"p50": pct(total, 50), "p95": pct(total, 95), "p99": pct(total, 99)},
        "avg_tps": round(statistics.mean(tps), 1) if tps else 0,
    }


async def main(quant: str):
    async with httpx.AsyncClient() as client:
        try:
            r = await client.get(f"{BASE_URL}/health")
            info = r.json()
            print(f"Server: model={info['model']}  mode={info['mode']}")
            if info["model"] != quant:
                print(f"WARNING: server is running {info['model']} but you passed --quant {quant}")
        except Exception:
            print("ERROR: server not running. Start with: python -m phase2.server")
            return

    all_results = []
    print(f"\n{'Conc':>5}  {'Errors':>6}  {'TTFT p50':>9}  {'TTFT p99':>9}  {'Total p99':>10}  {'Req/s':>6}  {'Tok/s':>6}")
    print("─" * 65)

    for c in CONCURRENCY_LEVELS:
        r = await run_level(c, quant)
        all_results.append(r)
        print(
            f"{r['concurrency']:>5}  "
            f"{r['errors']:>6}  "
            f"{r['ttft']['p50']:>8}ms  "
            f"{r['ttft']['p99']:>8}ms  "
            f"{r['total']['p99']:>9}ms  "
            f"{r['throughput_rps']:>6}  "
            f"{r['avg_tps']:>6}"
        )

    out = RESULTS_DIR / f"{quant}_results.json"
    out.write_text(json.dumps(all_results, indent=2))
    print(f"\nSaved to {out}")
    print("Run plot.py after collecting both q4 and q8 results.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quant", choices=["q4", "q8"], default="q4")
    args = parser.parse_args()
    asyncio.run(main(args.quant))
