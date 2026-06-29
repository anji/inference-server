"""
Phase 1: Load a quantized model and run basic inference.
Measures TTFT and total generation time separately.
"""

import time
import sys
from pathlib import Path
from llama_cpp import Llama

# ---------------------------------------------------------------------------
# Model paths — download both and point these at your .gguf files
# ---------------------------------------------------------------------------
MODELS_DIR = Path(__file__).parent.parent / "models"

MODEL_PATHS = {
    "q4": MODELS_DIR / "qwen3-4b-q4_k_m.gguf",
    "q8": MODELS_DIR / "qwen3-4b-q8_0.gguf",
}

# n_gpu_layers=-1 means "offload everything to Metal" on Apple Silicon.
# n_ctx is the context window (prompt + generated tokens combined).
def load_model(quantization: str, n_ctx: int = 4096) -> Llama:
    path = MODEL_PATHS[quantization]
    if not path.exists():
        raise FileNotFoundError(f"Model not found: {path}\nRun: python phase1/download_models.py")

    print(f"Loading {quantization} model from {path.name} ...")
    t0 = time.perf_counter()
    model = Llama(
        model_path=str(path),
        n_gpu_layers=-1,   # Metal: put all layers on GPU
        n_ctx=n_ctx,
        verbose=False,     # suppress llama.cpp noise; flip to True to see layer loading
    )
    print(f"Loaded in {time.perf_counter() - t0:.2f}s")
    return model


def generate(model: Llama, prompt: str, max_tokens: int = 256) -> dict:
    """
    Run inference and return timing + output.

    TTFT (time to first token) measures prefill cost — scales with prompt length.
    Total time measures decode throughput — roughly linear with max_tokens.
    These are different bottlenecks and you want to track them separately.
    """
    first_token_time = None
    tokens = []
    t_start = time.perf_counter()

    # stream=True lets us intercept each token as it's generated
    for chunk in model(
        prompt,
        max_tokens=max_tokens,
        stream=True,
        echo=False,         # don't include prompt in output
        temperature=0.0,    # deterministic — important for reproducible benchmarks
    ):
        token_text = chunk["choices"][0]["text"]
        if first_token_time is None:
            first_token_time = time.perf_counter()
        tokens.append(token_text)

    t_end = time.perf_counter()

    ttft = (first_token_time - t_start) if first_token_time else 0.0
    total_time = t_end - t_start
    decode_time = total_time - ttft
    n_tokens = len(tokens)

    return {
        "output": "".join(tokens),
        "ttft_ms": round(ttft * 1000, 1),
        "total_ms": round(total_time * 1000, 1),
        "decode_ms": round(decode_time * 1000, 1),
        "n_tokens": n_tokens,
        "tokens_per_sec": round(n_tokens / decode_time, 1) if decode_time > 0 else 0,
    }


def run_baseline(quantization: str = "q4"):
    model = load_model(quantization)

    prompts = [
        ("short", "What is the capital of France?"),
        ("medium", "Explain the difference between TCP and UDP in two paragraphs."),
        ("long", "Write a detailed explanation of how hash tables work, including collision resolution strategies, load factors, and time complexity analysis for common operations."),
    ]

    print(f"\n{'─'*60}")
    print(f"  Baseline generation — {quantization.upper()} model")
    print(f"{'─'*60}\n")

    for label, prompt in prompts:
        print(f"[{label}] prompt ({len(prompt)} chars)")
        result = generate(model, prompt, max_tokens=200)
        print(f"  TTFT:         {result['ttft_ms']}ms")
        print(f"  Decode time:  {result['decode_ms']}ms")
        print(f"  Total:        {result['total_ms']}ms")
        print(f"  Tokens:       {result['n_tokens']} @ {result['tokens_per_sec']} tok/s")
        print(f"  Output:       {result['output'][:100].strip()}...")
        print()


if __name__ == "__main__":
    quant = sys.argv[1] if len(sys.argv) > 1 else "q4"
    if quant not in MODEL_PATHS:
        print(f"Usage: python phase1/infer.py [q4|q8]")
        sys.exit(1)
    run_baseline(quant)
