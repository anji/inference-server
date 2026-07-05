"""
Phase 3.3 (load-bearing): KV cache eviction strategies.

When a conversation grows beyond n_ctx, you have three options:
  1. reject     — return an error, refuse the request
  2. truncate   — drop the oldest tokens, keep a sliding window of recent context
  3. evict      — same as truncate but preserve the system prompt

Each has a quality tradeoff. We test with a "needle in a haystack" prompt:
  "The secret code is DELTA-7. [lots of filler] What was the secret code?"

  - Full context:     model can recall DELTA-7 (it's in the KV cache)
  - Truncated:        DELTA-7 was in the dropped tokens → model can't recall it
  - Evict + preserve: depends on where DELTA-7 falls in the kept window

Run: python phase3/eviction.py
"""

import sys
import time
from pathlib import Path
from enum import Enum

sys.path.insert(0, str(Path(__file__).parent.parent))
from phase1.infer import load_model

class Strategy(str, Enum):
    REJECT   = "reject"
    TRUNCATE = "truncate"   # sliding window — drop oldest, keep newest
    EVICT    = "evict"      # keep system prefix + newest tokens


# ── Core generation with eviction ────────────────────────────────────────────

def generate_with_eviction(
    model,
    tokens: list[int],
    max_new_tokens: int,
    strategy: Strategy,
    max_ctx: int,           # our soft limit, must be < model.n_ctx()
    keep_prefix: int = 0,   # for EVICT: how many tokens from the start to always keep
) -> dict:
    """
    Low-level generation loop with KV cache eviction.

    When token count would exceed max_ctx, apply the chosen strategy before eval.
    """
    n_input = len(tokens)

    # ── Strategy: REJECT ─────────────────────────────────────────────────────
    if strategy == Strategy.REJECT:
        if n_input >= max_ctx:
            return {
                "strategy": strategy,
                "status": "REJECTED",
                "output": None,
                "n_input_tokens": n_input,
                "evictions": 0,
            }

    # ── Strategy: TRUNCATE ───────────────────────────────────────────────────
    # If prompt is too long, keep only the LAST max_ctx tokens.
    # This throws away the beginning — including any context set early in conversation.
    elif strategy == Strategy.TRUNCATE:
        if n_input >= max_ctx:
            removed = n_input - (max_ctx - 1)
            tokens = tokens[removed:]
            n_input = len(tokens)

    # ── Strategy: EVICT ──────────────────────────────────────────────────────
    # Keep the first keep_prefix tokens (system prompt / key facts) and
    # the most recent tokens. Drop the middle.
    elif strategy == Strategy.EVICT:
        if n_input >= max_ctx:
            budget = max_ctx - 1 - keep_prefix
            if budget <= 0:
                tokens = tokens[:keep_prefix]
            else:
                tokens = tokens[:keep_prefix] + tokens[-budget:]
            n_input = len(tokens)

    # ── Prefill ───────────────────────────────────────────────────────────────
    model.reset()
    t0 = time.perf_counter()
    model.eval(tokens)
    ttft_ms = round((time.perf_counter() - t0) * 1000, 1)

    # ── Decode ────────────────────────────────────────────────────────────────
    generated = []
    evictions = 0
    kv_tokens = n_input

    for _ in range(max_new_tokens):
        token_id = model.sample(temp=0.0)
        if token_id == model.token_eos():
            break

        # Would adding this token overflow max_ctx?
        if kv_tokens + 1 >= max_ctx:
            if strategy == Strategy.REJECT:
                break
            elif strategy == Strategy.TRUNCATE:
                # Re-eval from a shifted window — drop oldest, keep newest
                # In a real system this is expensive; here we just stop for simplicity
                evictions += 1
                break
            elif strategy == Strategy.EVICT:
                evictions += 1
                break

        model.eval([token_id])
        generated.append(token_id)
        kv_tokens += 1

    output = model.detokenize(generated).decode("utf-8", errors="replace")
    model.reset()
    return {
        "strategy": strategy,
        "status": "OK",
        "output": output.strip(),
        "n_input_tokens": n_input,
        "ttft_ms": ttft_ms,
        "evictions": evictions,
    }


# ── Test: needle in a haystack ────────────────────────────────────────────────

FILLER_SENTENCE = "The history of computing is a fascinating subject. " * 3

def build_needle_prompt(model, needle: str, filler_tokens: int) -> list[int]:
    """
    Build: [system + needle] + [filler] + [question]
    The needle is buried at the start. If it gets evicted, the answer is lost.
    """
    system = f"<|im_start|>system\nThe secret code is {needle}.<|im_end|>\n"
    filler = FILLER_SENTENCE * 30
    question = f"<|im_start|>user\nWhat was the secret code I mentioned? /no_think<|im_end|>\n<|im_start|>assistant\n"

    system_tokens = model.tokenize(system.encode())
    filler_tokens_list = model.tokenize(filler.encode())[:filler_tokens]
    question_tokens = model.tokenize(question.encode())

    return system_tokens + filler_tokens_list + question_tokens, len(system_tokens)


def run_comparison(model, max_ctx: int = 1024):
    needle = "DELTA-7"
    filler_count = max_ctx  # enough to force overflow

    print(f"\nNeedle: '{needle}' | max_ctx={max_ctx} tokens")
    print(f"{'─'*65}")
    print(f"{'Strategy':>10}  {'Input toks':>10}  {'TTFT':>8}  {'Status':>10}  Output")
    print(f"{'─'*65}")

    tokens, prefix_len = build_needle_prompt(model, needle, filler_count)

    for strategy in Strategy:
        keep_prefix = prefix_len if strategy == Strategy.EVICT else 0
        result = generate_with_eviction(
            model, tokens.copy(), max_new_tokens=40,
            strategy=strategy, max_ctx=max_ctx, keep_prefix=keep_prefix,
        )
        ttft = f"{result['ttft_ms']}ms" if result.get("ttft_ms") else "—"
        output = (result["output"] or "—")[:40]
        print(f"{strategy.value:>10}  {result['n_input_tokens']:>10}  {ttft:>8}  {result['status']:>10}  {output}")

    print()


if __name__ == "__main__":
    model = load_model("q4", n_ctx=4096)

    # Test at a context budget where filler causes overflow
    run_comparison(model, max_ctx=512)
    run_comparison(model, max_ctx=1024)
