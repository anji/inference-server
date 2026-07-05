"""
Phase 3.4: TTFT scales with prompt length — measure it directly.

Prefill is one forward pass over ALL prompt tokens simultaneously.
That pass does O(n²) attention computation (each token attends to all previous).
TTFT should grow with prompt length — this is why long system prompts hurt latency.

Run: python phase3/ttft_vs_length.py
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from phase1.infer import load_model

RUNS = 3
QUESTION = "What does HTTP stand for? /no_think"
FILLER = "The quick brown fox jumps over the lazy dog. " * 10  # ~90 tokens per repeat

def build_prompt(model, target_tokens: int, question: str) -> tuple[list[int], int]:
    """Pad the system prompt with filler to hit approximately target_tokens total."""
    question_part = f"<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n"
    q_tokens = model.tokenize(question_part.encode())

    budget = max(0, target_tokens - len(q_tokens))
    filler_block = FILLER * 50
    filler_tokens = model.tokenize(filler_block.encode())[:budget]

    system_part = f"<|im_start|>system\n"
    sys_tokens = model.tokenize(system_part.encode())
    end_sys = model.tokenize("<|im_end|>\n".encode())

    all_tokens = sys_tokens + filler_tokens + end_sys + q_tokens
    return all_tokens, len(all_tokens)


def measure_ttft(model, tokens: list[int]) -> float:
    model.reset()
    t0 = time.perf_counter()
    model.eval(tokens)
    ttft = (time.perf_counter() - t0) * 1000
    # Sample one token to confirm model is responsive
    model.sample(temp=0.0)
    model.reset()
    return round(ttft, 1)


if __name__ == "__main__":
    model = load_model("q4", n_ctx=4096)

    targets = [100, 250, 500, 1000, 2000, 3000]
    print(f"\nTTFT vs prompt length  (avg of {RUNS} runs)")
    print(f"{'─'*50}")
    print(f"{'Target toks':>12}  {'Actual toks':>12}  {'TTFT (ms)':>10}")
    print(f"{'─'*50}")

    results = []
    for target in targets:
        tokens, actual = build_prompt(model, target, QUESTION)
        if actual >= model.n_ctx():
            print(f"{target:>12}  {actual:>12}  {'OVERFLOW':>10}")
            continue

        ttfts = [measure_ttft(model, tokens) for _ in range(RUNS)]
        avg_ttft = round(sum(ttfts) / RUNS, 1)
        print(f"{target:>12}  {actual:>12}  {avg_ttft:>10}")
        results.append((actual, avg_ttft))

    if len(results) >= 2:
        # Rough scaling factor: ms per token
        t1, ms1 = results[0]
        t2, ms2 = results[-1]
        ms_per_token = round((ms2 - ms1) / (t2 - t1), 2)
        print(f"\nApprox scaling: {ms_per_token} ms per additional token in prefill")
        print("(This is why large system prompts hurt TTFT in production)")
