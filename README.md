# Inference Server from Scratch

Learning project — build an inference server to understand KV cache, batching, quantization, and throughput vs latency. Not production code.

## Setup

```bash
# Create venv (one time)
python3 -m venv .venv
source .venv/bin/activate

# Install deps (Metal-accelerated llama.cpp for Apple Silicon)
CMAKE_ARGS="-DGGML_METAL=on" pip install llama-cpp-python==0.3.9
pip install huggingface-hub==0.27.0 psutil==6.1.1 fastapi uvicorn httpx

# Activate venv in every new terminal session
source .venv/bin/activate
```

## Phase 1 — Model Loading and Benchmarking

```bash
# Download models (Q4 = 2.5GB, Q8 = 4.3GB)
python phase1/download_models.py q4
python phase1/download_models.py q8

# Run baseline inference (warmup + 3-run average)
python phase1/infer.py q4
python phase1/infer.py q8

# Quality comparison: runs 20 prompts through both models
# Outputs phase1/result/quality_comparison.txt for manual scoring (1-3)
cd phase1 && python quality_eval.py && cd ..
```

## Phase 2 — Serving Loop

```bash
# Start server (naive mode — one request at a time)
MODE=naive python -m phase2.server

# Start server (batched mode — groups concurrent requests)
MODE=batched python -m phase2.server

# Manually test endpoints (server must be running)
curl http://localhost:8000/health

curl -X POST http://localhost:8000/v1/completions \
  -H "Content-Type: application/json" \
  -d '{"prompt": "What is the capital of France?", "max_tokens": 100}'

curl -X POST http://localhost:8000/v1/completions/stream \
  -H "Content-Type: application/json" \
  -d '{"prompt": "Explain TCP in two sentences.", "max_tokens": 100}'

# Benchmark — run in a second terminal while server is running
python phase2/bench.py --concurrency 1 --requests 10
python phase2/bench.py --concurrency 5 --requests 10
python phase2/bench.py --concurrency 10 --requests 10
```

## Project Structure

```
inference-server/
├── models/                    # Downloaded GGUF files (gitignored)
├── phase1/
│   ├── infer.py               # Model loading, generate(), warmup()
│   ├── download_models.py     # HuggingFace download script
│   ├── quality_eval.py        # 20-prompt quality comparison
│   └── result/                # Benchmark and quality outputs
├── phase2/
│   ├── server.py              # FastAPI server (delegate)
│   ├── scheduler.py           # Batch scheduler (load-bearing)
│   ├── bench.py               # Concurrency benchmark
│   └── results/               # Benchmark outputs
├── phase3/
│   ├── kv_monitor.py          # Watch KV cache grow token by token (load-bearing)
│   ├── ctx_limit.py           # Find context length ceiling
│   ├── eviction.py            # Reject / truncate / evict-oldest strategies (load-bearing)
│   ├── ttft_vs_length.py      # TTFT scaling with prompt length
│   └── results/               # Experiment outputs
├── phase4/
│   ├── bench.py               # Full sweep across concurrency levels
│   ├── plot.py                # Throughput-latency curve plot
│   ├── findings.md            # One-page findings doc (fill in after running)
│   └── results/               # JSON results + PNG plot
├── learnings.md               # Running notes on what each phase taught
├── outline.md                 # Project plan
└── README.md                  # This file — all commands to reproduce
```

## Phase 3 — KV Cache

```bash
# 3.1: Watch KV cache grow token by token (load-bearing)
python phase3/kv_monitor.py

# 3.2: Find the practical context length ceiling
python phase3/ctx_limit.py

# 3.3: KV cache eviction strategies + quality test (load-bearing)
python phase3/eviction.py

# 3.4: TTFT vs prompt length
python phase3/ttft_vs_length.py
```

## Phase 4 — Benchmarking + Findings

```bash
pip install matplotlib

# Run full sweep for each quant (server must be running with matching QUANTIZATION)
# Terminal 1:
QUANTIZATION=q4 MODE=batched python -m phase2.server
# Terminal 2:
python phase4/bench.py --quant q4

# Restart server for q8, then:
QUANTIZATION=q8 MODE=batched python -m phase2.server
python phase4/bench.py --quant q8

# Plot throughput-latency curves (needs both result files)
python phase4/plot.py

# Fill in real numbers in:
# phase4/findings.md
```

## Key configs

| Setting | Where | Default |
|---------|-------|---------|
| Model quantization | `phase1/infer.py` → `MODEL_PATHS` | q4 |
| Server quantization | `phase2/server.py` → `QUANTIZATION` | q4 |
| Scheduler mode | `MODE` env var | batched |
| Batch window | `phase2/scheduler.py` → `BATCH_WINDOW_MS` | 20ms |
| Max batch size | `phase2/scheduler.py` → `MAX_BATCH_SIZE` | 8 |
| Thinking mode | `phase1/infer.py` → `generate(..., thinking=True)` | off |
