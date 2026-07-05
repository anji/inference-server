# Inference Server — Findings

**Model:** Qwen3-4B · **Hardware:** Apple Silicon Mac · **Framework:** llama-cpp-python (Metal)

---

## 1. Quantization Tradeoff

| Metric | Q4_K_M | Q8_0 | Delta |
|--------|--------|------|-------|
| File size | 2.5 GB | 4.3 GB | Q4 is 42% smaller |
| Memory footprint | 2989 MB | 4311 MB | Q4 uses 31% less RAM |
| Avg tokens/sec (concurrency 1) | ~19 | ~12.5 | Q4 is 52% faster |
| Avg TTFT (concurrency 1) | ~185ms | ~170ms | Q8 slightly faster prefill |
| Quality score (20 prompts, 1–3) | 53/60 | 53/60 | No difference |

**Takeaway:** Q4_K_M is the right default for a 4B model. 52% faster decode, 31% less memory, identical quality on factual/reasoning/instruction tasks. Q8 is only worth it for long reasoning chains with thinking mode enabled.

---

## 2. Throughput-Latency Curve

*(Fill in after running `python phase4/bench.py --quant q4` and `--quant q8`)*

| Concurrency | Q4 req/s | Q8 req/s | Q4 TTFT p99 | Q8 TTFT p99 |
|-------------|----------|----------|-------------|-------------|
| 1 | 0.16 | 0.107 | 267.8ms| 332.7ms |
| 2 | 0.16 | 0.082 | 177.0ms| 643.1ms |
| 5 | 0.16 | 0.095 | 176.9ms | 228ms |
| 10 | 0.161 | 0.105 | 175.2ms | 221.5ms |

**Saturation point:** Concurrency 1. Throughput is flat at ~0.16 req/s (Q4) across all concurrency levels — adding more clients only grows the queue, it doesn't increase throughput. The model is the bottleneck; sequential decode means one request at a time regardless of how many clients are waiting.

See `phase4/results/throughput_latency.png` for the curve.

---

## 3. KV Cache Limits

| Parameter | Value |
|-----------|-------|
| Context window (n_ctx) | 4096 tokens |
| KV cache per token | ~112 KB (2 × 28 layers × 8 KV heads × 128 dim × 2 bytes) |
| KV cache at full context | ~448 MB |
| Practical usable context | ~3800 tokens (leaving ~300 tokens for response) |

**Eviction strategy comparison:**

| Strategy | Behaviour when context overflows | Quality impact |
|----------|----------------------------------|----------------|
| Reject | Returns error — refuses request | None (request fails) |
| Truncate | Drops oldest tokens | Loses early context — needle at start is gone |
| Evict + preserve prefix | Drops middle, keeps system prompt + recent | Preserves key facts set in system prompt |

---

## 4. TTFT vs Prompt Length

*(Fill in after running `python phase3/ttft_vs_length.py`)*

For q4
| Prompt tokens | TTFT (ms) |
|--------------|-----------|
| 100 | 600.1 |
| 250 | 1337.8 |
| 500 | 2555.0 |
| 1000 | 5094.2 |
| 2000 | 10774.9 |

**Scaling:** approximately 5.39ms per additional token in prefill.

Long system prompts are a real latency cost. A 2000-token system prompt adds ~10,775ms (~10.8 seconds) of TTFT to every request before a single output token is generated. Prefix caching (vLLM/SGLang) eliminates this by computing the system prompt's KV vectors once and reusing them across all requests.

---

## 5. Production Recommendation

For a hypothetical production deployment serving a chat assistant on a 4B model:

**Model:** Qwen3-4B at Q4_K_M. No quality loss at this task type, 52% faster decode, fits comfortably in 4GB VRAM leaving headroom for KV cache.

**Serving:** Use a framework with true continuous batching (vLLM) — our scheduler demonstrates the logic but sequential decode means throughput doesn't improve with concurrency. At concurrency 5, a real batched system would deliver ~5× the throughput.

**Context strategy:** Set a practical n_ctx of 4096. Implement evict-with-prefix-preservation for long conversations — keep the system prompt, evict the oldest turns when the window fills. Never silently truncate without logging; it's a quality degradation the model won't signal.

**Latency budget:** At concurrency 1, expect ~185ms TTFT + ~7ms per output token. Long system prompts (>500 tokens) add significant TTFT — use prefix caching or keep system prompts short.
