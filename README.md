# LLM Inference Server from Scratch

A minimal inference server built to understand what actually happens between "request arrives" and "token streams back" — the mechanics most engineers know from blog posts but haven't touched directly.

Built with `llama-cpp-python` on Apple Silicon (Metal). No Ollama, no vLLM — the serving loop is written by hand.

**Covers:** quantization tradeoffs · KV cache mechanics · continuous batching · TTFT vs throughput · context window limits · eviction strategies

---

## Key Findings

### Quantization: Q4 vs Q8, same quality

| Metric | Q4_K_M | Q8_0 |
|--------|--------|------|
| Memory | 2,989 MB | 4,311 MB |
| Decode speed | **19.4 tok/s** | 12.5 tok/s |
| TTFT | 185ms | 170ms |
| Quality (20 prompts, 1–3 scale) | **53/60** | **53/60** |

Q4_K_M uses 31% less memory and decodes 52% faster with no measurable quality difference on factual, reasoning, and instruction tasks. Q8 only wins at prefill speed — and by a small margin.

### TTFT scales linearly with prompt length

| Prompt tokens | TTFT |
|--------------|------|
| 100 | 600ms |
| 500 | 2,555ms |
| 1,000 | 5,094ms |
| 2,000 | **10,775ms** |

Prefill cost: ~5.4ms per token. A 2,000-token system prompt adds 10+ seconds of TTFT to every request. This is why prefix caching (vLLM, SGLang) exists — compute the system prompt's KV vectors once, reuse them across all requests.

### Server saturates at concurrency 1

| Concurrency | Throughput | Queue wait p99 |
|-------------|-----------|---------------|
| 1 | 0.16 req/s | 21ms |
| 2 | 0.16 req/s | 8,057ms |
| 5 | 0.16 req/s | 31,673ms |
| 10 | 0.16 req/s | 64,777ms |

Throughput is flat — adding more clients just grows the queue. Sequential decode means one request at a time regardless of concurrency. This is the problem true GPU batching (vLLM's PagedAttention) solves: a single forward pass that generates one decode token for all queued sequences simultaneously.

---

## What was built

**Phase 1 — Model loading and quantization**
- Load Qwen3-4B GGUF via llama-cpp-python with Metal offload
- Measure TTFT and decode throughput separately (different bottlenecks)
- Quality comparison: 20 prompts scored manually across Q4 and Q8

**Phase 2 — Serving loop**
- FastAPI server with `/v1/completions` and SSE streaming
- Async request queue: HTTP handler enqueues, background worker processes
- Naive (one at a time) vs batched scheduler — same throughput, different latency distribution

**Phase 3 — KV cache mechanics**
- Low-level generation loop: tokenize → eval (prefill) → sample → eval (decode), one token at a time
- Watch KV cache size grow step by step in real time
- Context length ceiling: find where n_ctx=4096 becomes a hard constraint
- Eviction strategies: reject / truncate / evict-with-prefix — with quality impact measured via needle-in-haystack prompt
- TTFT vs prompt length: confirm the linear scaling with direct measurement

**Phase 4 — Benchmarking**
- Full concurrency sweep (1/2/5/10) with TTFT p50/p95/p99, queue wait, throughput
- Q4 vs Q8 comparison on the same benchmark harness
- Throughput-latency curve

---

## Setup

Requires Python 3.11+ and an Apple Silicon Mac (M1/M2/M3/M4) or a machine with a CUDA GPU.

```bash
git clone <this-repo>
cd inference-server

python3 -m venv .venv
source .venv/bin/activate

# Metal-accelerated build for Apple Silicon
CMAKE_ARGS="-DGGML_METAL=on" pip install llama-cpp-python==0.3.9
pip install huggingface-hub==0.27.0 psutil==6.1.1 fastapi uvicorn httpx matplotlib

# Download models (~2.5GB for Q4, ~4.3GB for Q8)
python phase1/download_models.py q4
python phase1/download_models.py q8
```

---

## Running

```bash
# Phase 1 — baseline inference and quality comparison
python phase1/infer.py q4
cd phase1 && python quality_eval.py && cd ..

# Phase 2 — serving loop
QUANTIZATION=q4 MODE=batched python -m phase2.server   # terminal 1
python phase2/bench.py --concurrency 5                  # terminal 2

# Phase 3 — KV cache
python phase3/kv_monitor.py       # watch cache grow token by token
python phase3/ctx_limit.py        # find context ceiling
python phase3/eviction.py         # eviction strategy comparison
python phase3/ttft_vs_length.py   # TTFT vs prompt length

# Phase 4 — full benchmark
QUANTIZATION=q4 MODE=batched python -m phase2.server
python phase4/bench.py --quant q4
python phase4/plot.py             # after collecting both q4 and q8 results
```

---

## Project structure

```
inference-server/
├── phase1/
│   ├── infer.py               # Model loading, generate(), warmup()
│   ├── download_models.py     # HuggingFace GGUF download
│   └── quality_eval.py        # 20-prompt Q4 vs Q8 quality comparison
├── phase2/
│   ├── server.py              # FastAPI server with SSE streaming
│   ├── scheduler.py           # Naive and batched request scheduler
│   └── bench.py               # Concurrency benchmark
├── phase3/
│   ├── kv_monitor.py          # Low-level generation loop, KV cache logging
│   ├── ctx_limit.py           # Context window ceiling test
│   ├── eviction.py            # Reject / truncate / evict strategies
│   └── ttft_vs_length.py      # TTFT scaling with prompt length
├── phase4/
│   ├── bench.py               # Full benchmark sweep
│   ├── plot.py                # Throughput-latency plot
│   └── findings.md            # Filled findings doc with real numbers
├── learnings.md               # Concepts explained: Q/K/V, quantization, batching, KV cache
└── outline.md                 # Original project plan
```

---

## Stack

- **Model:** [Qwen3-4B](https://huggingface.co/bartowski/Qwen_Qwen3-4B-GGUF) (Apache 2.0) at Q4_K_M and Q8_0
- **Inference:** [llama-cpp-python](https://github.com/abetlen/llama-cpp-python) with Metal backend
- **Serving:** FastAPI + asyncio
- **Hardware:** Apple Silicon (unified memory, Metal GPU)
