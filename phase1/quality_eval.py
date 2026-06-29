"""
Phase 1.3: Run 20 prompts through Q4 and Q8, save outputs for manual scoring.

After running, open result/quality_comparison.txt and score each response 1-3:
  1 = wrong or incoherent
  2 = correct but incomplete/sloppy
  3 = correct and complete

Then fill in result/quality_scores.txt with your scores.
"""

import time
import psutil
import os
from pathlib import Path
from infer import load_model, warmup, generate

RESULTS_DIR = Path(__file__).parent / "result"
RESULTS_DIR.mkdir(exist_ok=True)

# 20 prompts across capability types — short answers so both models get a fair shot
PROMPTS = [
    # Factual recall
    ("fact-1",    "What is the speed of light in a vacuum?"),
    ("fact-2",    "Who wrote the novel '1984'?"),
    ("fact-3",    "What does HTTP stand for?"),
    ("fact-4",    "What year did the Berlin Wall fall?"),

    # Reasoning
    ("reason-1",  "If a train travels 60km/h for 2.5 hours, how far does it go? Show your working."),
    ("reason-2",  "I have 3 red and 5 blue balls in a bag. I draw two without replacement. What is the probability both are red?"),
    ("reason-3",  "A is taller than B. B is taller than C. Is A taller than C? Explain."),

    # Code
    ("code-1",    "Write a Python function that returns the nth Fibonacci number using memoization."),
    ("code-2",    "Write a SQL query to find the top 3 customers by total order value from an orders table with columns: customer_id, amount."),
    ("code-3",    "What is the time complexity of binary search and why?"),

    # Explanation / concept
    ("explain-1", "Explain what a database index is and when you would not want to use one."),
    ("explain-2", "What is the difference between a process and a thread?"),
    ("explain-3", "Explain what happens when you type a URL into a browser and press Enter. Be concise."),
    ("explain-4", "What is gradient descent?"),

    # Instruction following
    ("instruct-1", "List exactly 5 sorting algorithms, one per line, with no extra text."),
    ("instruct-2", "Translate 'The quick brown fox jumps over the lazy dog' into French."),
    ("instruct-3", "Summarize the TCP/IP model in exactly 3 bullet points."),

    # Edge cases / harder
    ("hard-1",    "What is the output of this Python code: print(0.1 + 0.2 == 0.3). Explain why."),
    ("hard-2",    "Explain the CAP theorem in simple terms with a real-world example."),
    ("hard-3",    "What is the difference between a mutex and a semaphore?"),
]


def measure_memory_mb() -> float:
    """RSS (resident set size) of this process in MB. On Apple Silicon this is unified memory."""
    proc = psutil.Process(os.getpid())
    return proc.memory_info().rss / (1024 ** 2)


def run_eval(quantization: str) -> tuple[list[dict], float]:
    mem_before = measure_memory_mb()
    model = load_model(quantization)
    mem_after = measure_memory_mb()
    model_mem_mb = mem_after - mem_before

    warmup(model)

    results = []
    for label, prompt in PROMPTS:
        result = generate(model, prompt, max_tokens=300)
        result["label"] = label
        result["prompt"] = prompt
        results.append(result)
        print(f"  [{label}] {result['ttft_ms']}ms TTFT, {result['tokens_per_sec']} tok/s")

    return results, model_mem_mb


def write_comparison(q4_results: list[dict], q8_results: list[dict],
                     q4_mem: float, q8_mem: float):
    out = RESULTS_DIR / "quality_comparison.txt"
    with open(out, "w") as f:
        f.write("QUANTIZATION QUALITY COMPARISON\n")
        f.write("Score each response: 1=wrong/incoherent  2=correct but incomplete  3=correct and complete\n")
        f.write("=" * 80 + "\n\n")
        f.write(f"Memory footprint:  Q4 = {q4_mem:.0f} MB   Q8 = {q8_mem:.0f} MB\n\n")

        for q4, q8 in zip(q4_results, q8_results):
            assert q4["label"] == q8["label"]
            f.write("─" * 80 + "\n")
            f.write(f"[{q4['label']}] {q4['prompt']}\n\n")
            f.write(f"Q4 ({q4['tokens_per_sec']} tok/s, TTFT {q4['ttft_ms']}ms):\n")
            f.write(q4["output"].strip() + "\n\n")
            f.write(f"Q8 ({q8['tokens_per_sec']} tok/s, TTFT {q8['ttft_ms']}ms):\n")
            f.write(q8["output"].strip() + "\n\n")
            f.write("Score Q4: _    Score Q8: _\n\n")

    print(f"\nComparison written to {out}")
    print("Open it, score each response 1-3, then we'll build the tradeoff table.")


if __name__ == "__main__":
    print("=== Q4 ===")
    q4_results, q4_mem = run_eval("q4")

    print("\n=== Q8 ===")
    q8_results, q8_mem = run_eval("q8")

    write_comparison(q4_results, q8_results, q4_mem, q8_mem)
