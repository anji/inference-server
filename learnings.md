# Inference Server — Learnings

## Model Types

Three stages, each producing a different model variant:

| Type | How it's made | Use it when |
|------|--------------|-------------|
| **Base** | Pre-trained on raw text, predicts next token | Fine-tuning input, not direct use |
| **Instruct / Chat** | Base + SFT on Q&A pairs + RLHF | All product use cases |
| **Reasoning** | Instruct + trained to produce a `<think>` scratchpad | Math, logic, hard coding problems |

Qwen3 merges base and instruct into one checkpoint — the same weights behave differently depending on whether you apply the chat template.

---

## Chat Templates

Instruct models are fine-tuned on a specific prompt format (ChatML for Qwen3):

```
<|im_start|>system
You are a helpful assistant.<|im_end|>
<|im_start|>user
What is the capital of France?<|im_end|>
<|im_start|>assistant
```

Without this format, the model treats input as raw text and generates continuations (more questions, related sentences) instead of answers.

**In code:** use `model.create_chat_completion(messages=[...])` — llama-cpp-python reads the template from GGUF metadata and applies it automatically. Calling `model(prompt)` directly bypasses the template.

---

## Quantization

Quantization compresses **model weights**, not tokens or inputs.

| Format | Bits/weight | 4B model size | Notes |
|--------|-------------|---------------|-------|
| float32 | 32 | ~16 GB | Training precision |
| float16 | 16 | ~8 GB | Standard inference |
| Q8 | 8 | ~4.3 GB | Near-lossless |
| Q4_K_M | 4 | ~2.5 GB | Best size/quality tradeoff |

**K-quants (the K in Q4_K_M):** instead of one fixed 16-bucket lookup table for all weights, K-quants calibrate buckets per block of weights and vary bit-width across layers. More sensitive layers get more bits. Better quality than naive Q4.

**On Apple Silicon:** Q4 dequantization overhead can make Q8 *faster* at prefill despite larger size — Metal's memory bandwidth is high enough that fewer compute steps wins over fewer bytes.

---

## GGUF Format

A single binary that packages:
- Model weights (quantized)
- Model metadata (architecture, hyperparams)
- Chat template (the ChatML format string)
- Tokenizer vocabulary

Successor to GGML, created by the llama.cpp project. Enables single-file model distribution without separate config files.

---

## TTFT vs Decode Throughput

Two separate bottlenecks, measured separately:

| Metric | What it measures | Scales with |
|--------|-----------------|-------------|
| **TTFT** (time to first token) | Prefill cost — one big matrix op over the whole prompt | Prompt length |
| **Tokens/sec** | Decode throughput — many small sequential ops, one per token | Roughly constant per token |

Prefill is one large parallel matrix multiply (fast per token). Decode is serial — each token attends to all previous tokens and can only generate one at a time (slow, memory-bandwidth bound).

This is why streaming matters: TTFT in streaming = time until user sees *anything*. Without streaming, the user waits for total time.

---

## Thinking Mode (Qwen3)

Qwen3 generates a `<think>...</think>` reasoning scratchpad before answering by default.

- **Useful for:** math, logic, code reasoning — the scratchpad is where it figures things out
- **Not useful for:** factual lookups, short answers, benchmarking throughput

**Disable:** append `/no_think` to the user message.

**Token budget:** think tokens count against `max_tokens`. If you want thinking on, add a separate `think_budget` on top of `max_tokens` so the actual answer doesn't get truncated.

---

## Benchmark Results (Qwen3-4B, Apple Silicon)

| Metric | Q4_K_M | Q8_0 |
|--------|--------|------|
| Memory | 2989 MB | 4311 MB |
| Avg tokens/sec | ~19 | ~12.5 |
| Avg TTFT | ~185ms | ~170ms |
| Quality (20 prompts, 1–3 scale) | 53/60 | 53/60 |

**Takeaway:** Q4 uses 30% less memory and decodes 52% faster with no measurable quality difference on factual, reasoning, and instruction-following tasks. Quality gap appears only on long outputs where truncation and accumulated rounding errors matter. Q4_K_M is the right default for a 4B model.

---

## Warm-up Effects

The first inference call after model load pays extra cost: Metal JIT compilation, GPU buffer allocation, cache initialization. This lands on the first prompt regardless of its length — making short prompts look artificially slow.

**Fix:** always run one throwaway generation (warmup) before benchmarking. Run each prompt N times and average.

---

---

## Phase 2: Serving Loop

### SSE Streaming

SSE (Server-Sent Events) is regular HTTP where the server keeps the connection open and pushes `data: ...\n\n` chunks. Each chunk is one token.

TTFT in streaming = time until first token reaches the client. It's lower than waiting for full completion even though total work is the same — the client starts reading while the model is still generating. This is why streaming matters for UX even when total latency doesn't change.

In FastAPI: `StreamingResponse` with `media_type="text/event-stream"`. Model inference runs in a daemon thread; tokens get put into an `asyncio.Queue`; the async SSE generator drains it.

### Async + Threading Split

FastAPI runs on asyncio (single-threaded event loop). Model inference is CPU/GPU-bound blocking code — if you call it directly in an async handler, it blocks the entire event loop and no other requests can be handled.

Fix: run blocking inference in a `ThreadPoolExecutor` via `await loop.run_in_executor(executor, fn)`. This offloads the blocking call to a thread while the event loop stays free.

Use `max_workers=1` in the executor — the model isn't thread-safe for concurrent calls.

### Request Queue Pattern

```
HTTP handler → enqueue(request) → await request.future
                                        ↑ resolved when done
Background task → dequeue → run model → future.set_result()
```

HTTP handler suspends (non-blocking) on `await future`. Background task does the actual work. This decouples request acceptance from request processing — the server can accept new requests while processing old ones.

## Continuous Batching — What It Actually Is

Continuous batching has two parts that are often conflated:

**1. The scheduler** (what we built): collect requests arriving close together into a batch, fire them as a group. Reduces event loop overhead. Identical throughput to naive sequential if the underlying compute is still serial.

**2. GPU-parallel forward pass** (what vLLM does): during decode, a single GPU kernel generates one token for *all* sequences in the batch simultaneously. This is where the throughput gain comes from — at batch size 5, you get ~5x more tokens per second.

Without (2), batching the scheduler alone shows no throughput improvement. Our version demonstrates (1) but not (2) because llama-cpp-python doesn't expose multi-sequence forward passes at the Python API level.

**Practical implication:** the queue wait grows linearly with concurrency on a single sequential model:
```
queue_wait_p99 ≈ (concurrency - 1) × avg_request_time
```
Batching breaks this relationship only when the forward pass is truly parallel.

**Batch window tradeoff:** waiting for a batch window adds latency to single requests (they wait for more to arrive). Only worth it if the parallel GPU speedup outweighs the wait. At low concurrency, naive mode wins. At high concurrency, batched wins — but only when true parallel decode is available.

---

## Memory on Apple Silicon

No separate VRAM — unified memory is shared between CPU and GPU. Measure model footprint via process RSS delta before/after model load (`psutil.Process().memory_info().rss`).

KV cache lives in this same unified memory pool and grows with sequence length — separate from weights, not quantized, stored in float16.

---

## Phase 3: KV Cache

### What Q, K, V actually are

The transformer attention mechanism gives each token three vectors:

```
Q (Query)  = "what am I searching for in the context?"
K (Key)    = "what do I advertise I contain?"
V (Value)  = "what do I actually hand over if someone attends to me?"
```

Attention math for token i:
```
score(i, j)  = Q_i · K_j          (dot product = how relevant j is to i)
weights      = softmax(all scores) (normalize to sum to 1)
output_i     = sum(weight_j × V_j) (weighted mix of what everyone contributes)
```

K and V are separate because what a token advertises (K, optimised for being found) and what it contributes (V, optimised for being useful) can differ. The model learns both during training.

### Why only K and V are cached

- **Q** is only needed when generating that specific token. Once generated, its Q is never used again.
- **K and V** are what a token offers to every future token. They never change once computed.

So: compute K and V for each token once, store them, reuse across all future decode steps. Without the cache, every decode step would recompute K and V for all previous tokens from scratch.

### KV cache size per token

```
2 (K + V) × n_layers × n_kv_heads × head_dim × 2 bytes (float16)

Qwen3-4B: 2 × 28 × 8 × 128 × 2 = 112 KB per token
Full 4096-token context: ~448 MB of KV cache
```

### Where everything lives

```
GPU VRAM:
  - model weights (~2.5GB for Q4) — static, loaded once, never cleared
  - KV cache — dynamic, grows during a request, cleared between requests

CPU RAM (service layer):
  - conversation history as TEXT
  - request queue, business logic
```

These are different things. The service layer holds text. The KV cache is on the GPU.

### LLMs are stateless between requests

The model has no memory between calls. Every new message, the service layer reconstructs the full conversation history as text and sends it from scratch. The GPU computes fresh K and V for every token on every request.

```
Turn 3 request: [system] [user:hi] [assistant:hello] [user:2+2?] [assistant:4] [user:why?]
                 ←── entire history sent again ──────────────────────────────────────────→
```

The KV cache within a single request is stateful (grows token by token). Between requests it is cleared. "Stateless" means between conversations, not within them.

### Context window composition

Every token in the context window counts from the same n_ctx budget:
```
n_ctx = prompt_tokens + generated_tokens
      = (system + history + current_question) + response_so_far
```

"Remaining slots" = n_ctx − prompt_tokens = maximum response length before the model hits the ceiling mid-decode.

### KV cache eviction strategies

When prompt + history exceeds n_ctx, the serving layer has three options before sending to the GPU:

| Strategy | What happens | Quality impact |
|----------|-------------|----------------|
| **Reject** | Return error to client | No degradation, just failure |
| **Truncate** | Drop oldest tokens, keep newest | Loses early context (needle at start = gone) |
| **Evict with prefix** | Keep system prompt + newest tokens, drop middle | Preserves key facts in system prompt |

The eviction decision is made by the serving layer (on text). The KV cache being evicted is on the GPU. The serving layer controls what goes in; the GPU holds what's already there.

### Prefix caching (production)

In vLLM / SGLang, the system prompt's KV vectors are computed once and kept in GPU VRAM permanently across all requests. The serving layer tracks which tokens already have cached K/V so it only runs prefill for new tokens. Same system prompt across 1000 requests → prefill cost paid once.

### TTFT scales with prompt length

Prefill is one forward pass over all prompt tokens. Each token attends to all previous tokens (O(n²) attention). TTFT grows roughly linearly with prompt length in practice:

```
100-token prompt  → TTFT ~X ms
500-token prompt  → TTFT ~3–4× longer
2000-token prompt → TTFT ~10–15× longer
```

This is why large system prompts hurt latency. Every request pays the prefill cost for the entire system prompt unless prefix caching is in use.

