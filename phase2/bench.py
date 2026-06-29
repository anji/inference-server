"""
Phase 2 benchmark: send concurrent requests, measure TTFT and latency percentiles.

Usage:
  python phase2/bench.py --concurrency 1
  python phase2/bench.py --concurrency 5
  python phase2/bench.py --concurrency 10

Requires the server to be running:
  python -m phase2.server
"""

import argparse
import asyncio
import json
import statistics
import time

import httpx

BASE_URL = "http://localhost:8000"

PROMPTS = [
    "What is the capital of France?",
    "Explain the difference between TCP and UDP in two sentences.",
    "What does HTTP stand for?",
    "Write a Python function to reverse a string.",
    "What is the time complexity of quicksort?",
    "What year did World War II end?",
    "Explain what a hash table is in two sentences.",
    "What is the difference between a stack and a queue?",
    "What does DNS stand for and what does it do?",
    "Write a SQL query to count rows in a table called users.",
]


async def send_request(client: httpx.AsyncClient, prompt: str) -> dict:
    t_start = time.perf_counter()
    resp = await client.post(
        f"{BASE_URL}/v1/completions",
        json={"prompt": prompt, "max_tokens": 150},
        timeout=120.0,
    )
    total_ms = round((time.perf_counter() - t_start) * 1000, 1)
    data = resp.json()
    data["client_total_ms"] = total_ms  # includes network roundtrip
    return data


async def run_benchmark(concurrency: int, n_requests: int = 20):
    # Check server is up
    async with httpx.AsyncClient() as client:
        try:
            r = await client.get(f"{BASE_URL}/health")
            health = r.json()
        except Exception:
            print("ERROR: server not running. Start with: python -m phase2.server")
            return

    print(f"\nMode: {health['mode']}  |  Model: {health['model']}  |  Concurrency: {concurrency}  |  Requests: {n_requests}")
    print("─" * 60)

    semaphore = asyncio.Semaphore(concurrency)

    async def bounded_request(client, prompt):
        async with semaphore:
            return await send_request(client, prompt)

    # Cycle through prompts to get n_requests
    prompts = [PROMPTS[i % len(PROMPTS)] for i in range(n_requests)]

    t_wall_start = time.perf_counter()
    async with httpx.AsyncClient() as client:
        tasks = [bounded_request(client, p) for p in prompts]
        results = await asyncio.gather(*tasks)
    wall_time = time.perf_counter() - t_wall_start

    # Compute percentiles
    def pct(values, p):
        return round(sorted(values)[int(len(values) * p / 100)], 1)

    ttft       = [r["ttft_ms"] for r in results]
    queue_wait = [r["queue_wait_ms"] for r in results]
    total      = [r["client_total_ms"] for r in results]
    tps        = [r["tokens_per_sec"] for r in results]

    print(f"\nTTFT (ms)         p50={pct(ttft,50)}  p95={pct(ttft,95)}  p99={pct(ttft,99)}")
    print(f"Queue wait (ms)   p50={pct(queue_wait,50)}  p95={pct(queue_wait,95)}  p99={pct(queue_wait,99)}")
    print(f"Total (ms)        p50={pct(total,50)}  p95={pct(total,95)}  p99={pct(total,99)}")
    print(f"Throughput        {round(n_requests / wall_time, 2)} req/s   avg {round(statistics.mean(tps), 1)} tok/s")
    print()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--requests", type=int, default=20)
    args = parser.parse_args()

    asyncio.run(run_benchmark(args.concurrency, args.requests))
