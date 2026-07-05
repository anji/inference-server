"""
Phase 3.1 (load-bearing): watch the KV cache grow token by token.

Uses the low-level llama-cpp API instead of create_chat_completion so we
control each step of the loop manually:
  tokenize → eval (prefill) → sample → eval (one token) → repeat

The KV cache is not a single object you can inspect — it lives inside the
model context as allocated GPU memory. We track its logical size (token count)
ourselves and compute the memory footprint from the model architecture.

Run: python phase3/kv_monitor.py
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from phase1.infer import load_model

# ── KV cache math ─────────────────────────────────────────────────────────────
# For each token in the context, the model stores a Key and a Value vector
# for every layer and every KV head. These live in GPU memory for the
# entire duration of the request — that's the KV cache.
#
# Qwen3-4B architecture (from model card):
#   28 transformer layers
#   8 KV heads (GQA — fewer KV heads than query heads to save memory)
#   128 head dimension
#   float16 (2 bytes per value)
#
# Per-token KV cache size:
#   2 (K + V) × 28 (layers) × 8 (KV heads) × 128 (head dim) × 2 (bytes)
#   = 114,688 bytes ≈ 112 KB per token

N_LAYERS   = 28
N_KV_HEADS = 8
HEAD_DIM   = 128
BYTES_PER_ELEMENT = 2  # float16

KV_BYTES_PER_TOKEN = 2 * N_LAYERS * N_KV_HEADS * HEAD_DIM * BYTES_PER_ELEMENT


def kv_mb(n_tokens: int) -> float:
    return round(n_tokens * KV_BYTES_PER_TOKEN / (1024 ** 2), 2)


def generate_with_kv_logging(model, prompt: str, max_new_tokens: int = 50):
    """
    Low-level generation loop. Every token decode step prints the KV cache size.
    This is what create_chat_completion hides from you.
    """
    # Apply ChatML template manually so the model responds like an instruct model
    formatted = (
        f"<|im_start|>user\n{prompt} /no_think<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )

    # Tokenize: text → list of integer token IDs
    prompt_tokens = model.tokenize(formatted.encode())
    n_prompt = len(prompt_tokens)

    print(f"\nPrompt: {n_prompt} tokens")
    print(f"KV cache before prefill: 0 tokens  (0.00 MB)")

    # ── PREFILL ───────────────────────────────────────────────────────────────
    # Process the entire prompt in one forward pass.
    # All n_prompt K and V vectors are computed and stored in GPU memory at once.
    t_prefill_start = time.perf_counter()
    model.eval(prompt_tokens)
    ttft = (time.perf_counter() - t_prefill_start) * 1000

    kv_tokens = n_prompt
    print(f"KV cache after  prefill: {kv_tokens} tokens  ({kv_mb(kv_tokens)} MB)  [prefill took {ttft:.1f}ms]")
    print(f"\n{'─'*55}")
    print(f"{'Step':>4}  {'KV tokens':>10}  {'KV MB':>8}  {'Token':>10}")
    print(f"{'─'*55}")

    # ── DECODE ────────────────────────────────────────────────────────────────
    # Generate one token at a time. Each step:
    #   1. Sample the next token from the model's output distribution
    #   2. Eval it — this adds ONE new K/V pair per layer to the cache
    #   3. KV cache grows by KV_BYTES_PER_TOKEN bytes
    generated_ids = []
    for step in range(max_new_tokens):
        token_id = model.sample(temp=0.0)

        if token_id == model.token_eos():
            print(f"\n[EOS at step {step}]")
            break

        model.eval([token_id])
        kv_tokens += 1
        generated_ids.append(token_id)

        token_str = model.detokenize([token_id]).decode("utf-8", errors="replace")
        print(f"{step+1:>4}  {kv_tokens:>10}  {kv_mb(kv_tokens):>7} MB  {repr(token_str):>10}")

    output = model.detokenize(generated_ids).decode("utf-8", errors="replace")
    print(f"\nOutput: {output.strip()}")
    print(f"\nFinal KV cache: {kv_tokens} tokens = {kv_mb(kv_tokens)} MB")
    print(f"Max context (n_ctx=4096): {kv_mb(4096)} MB when full")

    # Reset KV cache so the model is ready for the next call
    model.reset()


if __name__ == "__main__":
    model = load_model("q4", n_ctx=4096)
    generate_with_kv_logging(model, "What is the capital of France?", max_new_tokens=30)
