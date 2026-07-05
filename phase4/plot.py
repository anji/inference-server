"""
Phase 4: plot throughput-latency curves for Q4 and Q8.

Reads phase4/results/q4_results.json and q8_results.json produced by bench.py.
Saves phase4/results/throughput_latency.png

Usage:
  python phase4/plot.py
"""

import json
from pathlib import Path

try:
    import matplotlib.pyplot as plt
    import matplotlib.ticker as ticker
except ImportError:
    print("Run: pip install matplotlib")
    raise

RESULTS_DIR = Path(__file__).parent / "results"


def load(quant: str) -> list[dict]:
    path = RESULTS_DIR / f"{quant}_results.json"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Run bench.py --quant {quant} first.")
    return json.loads(path.read_text())


def plot():
    q4 = load("q4")
    q8 = load("q8")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Qwen3-4B: Q4_K_M vs Q8_0 — Throughput / Latency", fontsize=13, fontweight="bold")

    colors = {"q4": "#2563eb", "q8": "#dc2626"}

    # ── Left plot: throughput vs concurrency ──────────────────────────────────
    ax1 = axes[0]
    for label, data in [("Q4_K_M", q4), ("Q8_0", q8)]:
        key = label[:2].lower()
        x = [d["concurrency"] for d in data]
        y = [d["throughput_rps"] for d in data]
        ax1.plot(x, y, marker="o", label=label, color=colors[key], linewidth=2)

    ax1.set_xlabel("Concurrency")
    ax1.set_ylabel("Throughput (req/s)")
    ax1.set_title("Throughput vs Concurrency")
    ax1.xaxis.set_major_locator(ticker.FixedLocator([1, 2, 5, 10]))
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # ── Right plot: TTFT p99 vs concurrency ───────────────────────────────────
    ax2 = axes[1]
    for label, data in [("Q4_K_M", q4), ("Q8_0", q8)]:
        key = label[:2].lower()
        x = [d["concurrency"] for d in data]
        y_p50 = [d["ttft"]["p50"] for d in data]
        y_p99 = [d["ttft"]["p99"] for d in data]
        ax2.plot(x, y_p99, marker="o", label=f"{label} p99", color=colors[key], linewidth=2)
        ax2.plot(x, y_p50, marker="s", label=f"{label} p50", color=colors[key],
                 linewidth=1.5, linestyle="--", alpha=0.6)

    ax2.set_xlabel("Concurrency")
    ax2.set_ylabel("TTFT (ms)")
    ax2.set_title("TTFT p50 / p99 vs Concurrency")
    ax2.xaxis.set_major_locator(ticker.FixedLocator([1, 2, 5, 10]))
    ax2.legend(fontsize=8)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    out = RESULTS_DIR / "throughput_latency.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Saved to {out}")
    plt.show()


if __name__ == "__main__":
    plot()
