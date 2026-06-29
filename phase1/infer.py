"""
Phase 1: Load a quantized model and run basic inference.
Measures TTFT and total generation time separately.
"""

import time
import sys
from pathlib import Path
from llama_cpp import Llama

MODELS_DIR = Path(__file__).parent.parent / "models"

MODEL_PATHS = {
    "q4": MODELS_DIR / "qwen3-4b-q4_k_m.gguf",
    "q8": MODELS_DIR / "qwen3-4b-q8_0.gguf",
}

RUNS = 3  # how many times to run each prompt and average


def load_model(quantization: str, n_ctx: int = 4096) -> Llama:
    path = MODEL_PATHS[quantization]
    if not path.exists():
        raise FileNotFoundError(f"Model not found: {path}\nRun: python phase1/download_models.py")

    print(f"Loading {quantization} model from {path.name} ...")
    t0 = time.perf_counter()
    model = Llama(
        model_path=str(path),
        n_gpu_layers=-1,  # Metal: offload all layers to GPU
        n_ctx=n_ctx,
        verbose=False,
    )
    print(f"Loaded in {time.perf_counter() - t0:.2f}s")
    return model


def warmup(model: Llama):
    """Throwaway generation to fire Metal JIT and allocate GPU buffers before benchmarking."""
    print("Warming up...")
    for _ in model.create_chat_completion(
        messages=[{"role": "user", "content": "Hi"}],
        max_tokens=5,
        stream=True,
    ):
        pass
    print("Done.\n")


def generate(model: Llama, prompt: str, max_tokens: int = 256,
             thinking: bool = False, think_budget: int = 1024) -> dict:
    """
    Run chat inference and return timing + output.

    thinking=False  → appends /no_think; model answers directly.
    thinking=True   → model reasons in a <think> block first, then answers.
                      think_budget is added on top of max_tokens so the scratchpad
                      doesn't eat into the answer's token allocation.

    TTFT measures prefill cost — scales with prompt length.
    tokens_per_sec measures decode throughput — roughly constant per token.
    """
    content = prompt if thinking else f"{prompt} /no_think"
    # When thinking is on, total budget = scratchpad + answer.
    # We don't know how long the think block will be, so we add a fixed budget for it.
    total_tokens = max_tokens + (think_budget if thinking else 0)

    first_token_time = None
    raw_chunks = []
    t_start = time.perf_counter()

    for chunk in model.create_chat_completion(
        messages=[{"role": "user", "content": content}],
        max_tokens=total_tokens,
        stream=True,
        temperature=0.0,  # deterministic — important for reproducible benchmarks
    ):
        token_text = chunk["choices"][0]["delta"].get("content", "")
        if token_text and first_token_time is None:
            first_token_time = time.perf_counter()
        raw_chunks.append(token_text)

    t_end = time.perf_counter()

    full_output = "".join(raw_chunks)

    # Strip <think>...</think> so callers always get the clean answer.
    # The think block is useful for debugging but shouldn't affect quality scores.
    import re
    clean_output = re.sub(r"<think>.*?</think>", "", full_output, flags=re.DOTALL).strip()

    ttft = (first_token_time - t_start) if first_token_time else 0.0
    total_time = t_end - t_start
    decode_time = total_time - ttft
    n_tokens = len([t for t in raw_chunks if t])

    return {
        "output": clean_output,
        "ttft_ms": round(ttft * 1000, 1),
        "total_ms": round(total_time * 1000, 1),
        "decode_ms": round(decode_time * 1000, 1),
        "n_tokens": n_tokens,
        "tokens_per_sec": round(n_tokens / decode_time, 1) if decode_time > 0 else 0,
    }


def run_baseline(quantization: str = "q4"):
    model = load_model(quantization)
    warmup(model)

    prompts = [
        ("short",  "What is the capital of France?"),
        ("medium", "Explain the difference between TCP and UDP in two paragraphs."),
        ("long",   "Write a detailed explanation of how hash tables work, including collision resolution strategies, load factors, and time complexity analysis for common operations."),
    ]

    print(f"{'─'*60}")
    print(f"  Baseline generation — {quantization.upper()} model  (avg of {RUNS} runs)")
    print(f"{'─'*60}\n")

    for label, prompt in prompts:
        results = [generate(model, prompt, max_tokens=200) for _ in range(RUNS)]
        avg = lambda key: round(sum(r[key] for r in results) / RUNS, 1)

        print(f"[{label}] prompt ({len(prompt)} chars)")
        print(f"  TTFT:         {avg('ttft_ms')}ms")
        print(f"  Decode time:  {avg('decode_ms')}ms")
        print(f"  Total:        {avg('total_ms')}ms")
        print(f"  Tokens:       {results[0]['n_tokens']} @ {avg('tokens_per_sec')} tok/s")
        print(f"  Output:       {results[0]['output'][:120].strip()}...")
        print()


if __name__ == "__main__":
    quant = sys.argv[1] if len(sys.argv) > 1 else "q4"
    if quant not in MODEL_PATHS:
        print(f"Usage: python phase1/infer.py [q4|q8]")
        sys.exit(1)
    run_baseline(quant)
