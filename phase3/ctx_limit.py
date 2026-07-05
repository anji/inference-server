"""
Phase 3.2: find the practical context length ceiling.

The model was loaded with n_ctx=4096, which is the hard ceiling.
This script probes what happens at the boundary and shows the KV cache
composition (filler vs question tokens) for each run.

Run: python phase3/ctx_limit.py
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from phase1.infer import load_model

FILLER = (
    "The history of computing is a fascinating journey through decades of innovation. "
    "Early computers filled entire rooms and required teams of engineers to operate. "
    "Transistors replaced vacuum tubes, integrated circuits replaced transistors, "
    "and microprocessors brought computing to the desktop. "
)
QUESTION = "What does HTTP stand for?"


def build_prompt_tokens(model, target_total: int) -> tuple[list[int], dict]:
    """
    Build a tokenized prompt padded with filler to approach target_total tokens.
    Returns (token_ids, breakdown) where breakdown shows what fills the context.
    """
    question_str = (
        f"<|im_start|>user\n"
        f"{QUESTION} /no_think<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )
    q_tokens = model.tokenize(question_str.encode())

    filler_budget = max(0, target_total - len(q_tokens))
    filler_block = FILLER * 60
    filler_tokens = model.tokenize(filler_block.encode())[:filler_budget]

    # Prepend filler as part of the user message
    prefix = model.tokenize(f"<|im_start|>user\n".encode())
    suffix = model.tokenize(f"\n\n{QUESTION} /no_think<|im_end|>\n<|im_start|>assistant\n".encode())
    all_tokens = prefix + filler_tokens + suffix

    breakdown = {
        "filler":   len(filler_tokens),
        "question": len(suffix) + len(prefix),
        "total":    len(all_tokens),
    }
    return all_tokens, breakdown


def probe(model, target: int, max_new_tokens: int = 60) -> dict:
    tokens, breakdown = build_prompt_tokens(model, target)
    actual = breakdown["total"]
    n_ctx = model.n_ctx()

    base = {
        "target":    target,
        "breakdown": breakdown,
        "n_ctx":     n_ctx,
        "remaining": n_ctx - actual,
    }

    if actual >= n_ctx:
        return {**base, "status": "OVERFLOW", "ttft_ms": None, "output": None}

    model.reset()
    t0 = time.perf_counter()
    try:
        model.eval(tokens)
        ttft_ms = round((time.perf_counter() - t0) * 1000, 1)

        generated = []
        for _ in range(max_new_tokens):
            token_id = model.sample(temp=0.0)
            if token_id == model.token_eos():
                break
            if actual + len(generated) >= n_ctx - 1:
                output = model.detokenize(generated).decode("utf-8", errors="replace")
                model.reset()
                return {**base, "status": "HIT LIMIT MID-DECODE",
                        "ttft_ms": ttft_ms, "output": output.strip()}
            model.eval([token_id])
            generated.append(token_id)

        output = model.detokenize(generated).decode("utf-8", errors="replace")
        model.reset()
        return {**base, "status": "OK", "ttft_ms": ttft_ms, "output": output.strip()}

    except Exception as e:
        model.reset()
        return {**base, "status": f"ERROR: {e}", "ttft_ms": None, "output": None}


def print_result(r: dict):
    b = r["breakdown"]
    width = 60
    print(f"\n{'━'*width}")
    print(f"  Target: ~{r['target']} tokens  |  n_ctx: {r['n_ctx']}")
    print(f"{'━'*width}")
    print(f"  KV cache composition:")
    print(f"    filler tokens   : {b['filler']:>6}")
    print(f"    question tokens : {b['question']:>6}")
    print(f"    ─────────────────────")
    print(f"    total in cache  : {b['total']:>6}  ({b['total']/r['n_ctx']*100:.1f}% of n_ctx)")
    print(f"    remaining slots : {r['remaining']:>6}  (available for response)")
    print()
    if r["ttft_ms"]:
        print(f"  TTFT (prefill):  {r['ttft_ms']}ms")
    print(f"  Status:          {r['status']}")
    if r["output"]:
        print(f"  Response:")
        # Word-wrap at 55 chars
        words = r["output"].split()
        line, lines = [], []
        for w in words:
            if sum(len(x)+1 for x in line) + len(w) > 55:
                lines.append(" ".join(line))
                line = [w]
            else:
                line.append(w)
        if line:
            lines.append(" ".join(line))
        for l in lines:
            print(f"    {l}")
    else:
        print(f"  Response:        (none)")


if __name__ == "__main__":
    model = load_model("q4", n_ctx=4096)

    print(f"\n{'='*60}")
    print(f"  Context Limit Probe   (n_ctx = {model.n_ctx()})")
    print(f"  Question: \"{QUESTION}\"")
    print(f"{'='*60}")

    for target in [256, 512, 1024, 2048, 3500, 3900, 4050]:
        result = probe(model, target)
        print_result(result)
        if result["status"] == "OVERFLOW":
            print("\n  [stopping — remaining targets would also overflow]")
            break
