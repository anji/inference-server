# Project 1 — Inference Server from Scratch

**Focus:** KV cache, batching, quantization tradeoffs, throughput vs latency  
**Goal:** Build an honest mental model of what happens between "request arrives" and "token streams back."

---

## Load-Bearing vs Delegate

**Build by hand:**
- Continuous batching loop (Phase 2.4)
- KV cache mechanics (Phase 3)

**Generate / delegate:**
- FastAPI server, SSE streaming, CLI, benchmark harness plumbing, plotting

**Self-test:** Explain without notes why prefill is one big matrix op and decode is many small ones — and why TTFT scales with prompt length but per-token decode is roughly constant.

---

## Tech Stack

| Component    | Tool                          |
|--------------|-------------------------------|
| Language     | Python 3.11+                  |
| Model        | Qwen3 4B or Gemma 3 4B        |
| Quantization | llama-cpp-python              |
| Serving      | Raw FastAPI + asyncio         |
| Benchmarking | Custom CLI                    |
| Profiling    | py-spy or torch.profiler      |

**Hardware:** 4B model at Q4 runs on 16GB Mac. Rent a GPU (RunPod/Vast.ai) only for active benchmarking days.

---

## Phase 1: Environment + Model (Day 1–2)

1. Load Qwen3 4B at Q8 and Q4 via `llama-cpp-python`. No server yet — just prompt → completion.
2. Measure TTFT vs total generation time separately. These measure different things (prefill vs decode).
3. Run 20 fixed prompts through Q8 and Q4. Score quality 1–3 manually. Record VRAM for each. → quantization tradeoff table.

## Phase 2: Serving Loop (Day 3–5)

1. Minimal FastAPI `/completions` — prompt in, text + token count out. No streaming.
2. Add SSE streaming. Measure TTFT in streaming case vs waiting for full completion.
3. Naive request queue — sequential processing. Measure p99 latency under 5 concurrent requests.
4. **Continuous batching (load-bearing):** group waiting requests, single forward pass. Measure throughput gain.
5. Log every request: queue wait, prefill time, decode time/token, total time, token count.

## Phase 3: KV Cache + Memory (Day 5–7)

1. Profile VRAM during generation. Add logging that prints KV cache size after each token. Watch it grow.
2. Find the practical context length ceiling for your hardware/quantization combo.
3. **KV cache eviction (load-bearing):** implement reject, truncate, and evict-oldest. Measure quality impact of each.
4. Send the same question with 100 / 500 / 2000-token system prompts. Record TTFT for each.

## Phase 4: Benchmarking (Day 7–9)

1. Run 20–30 prompts at concurrency 1 / 2 / 5 / 10. Record TTFT p50/p95/p99, tokens/sec, error rate.
2. Plot the throughput-latency curve. Find the saturation point.
3. Compare Q4 vs Q8 on the benchmark. Write a one-paragraph recommendation.
4. Write a one-page findings doc: quantization table, throughput-latency curve, KV cache limits, recommendation.
