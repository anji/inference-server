"""
Phase 2 — load-bearing code: the request queue and batch scheduler.

Two modes, swappable at startup:
  naive    — process requests one at a time, full completion before next starts
  batched  — collect requests within a time window, fire them as a group

The measurable difference between the two is throughput under concurrency.
Under light load they're identical. Under heavy load, batched processes more
requests per second because it eliminates the idle gap between completions.

What this is NOT: true GPU-level continuous batching (vLLM / TensorRT-LLM).
In production, a single forward pass processes ALL sequences simultaneously —
decode tokens for request 1, 2, 3 are generated in parallel on the GPU.
llama-cpp-python doesn't expose that API cleanly, so here we process
sequentially within each batch. The scheduler logic is identical to production;
only the forward-pass parallelism is missing.
"""

import asyncio
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Optional

from phase1.infer import generate

# ── Tunable parameters ────────────────────────────────────────────────────────
BATCH_WINDOW_MS = 20    # how long to wait collecting a batch (milliseconds)
MAX_BATCH_SIZE = 8      # cap so one batch can't monopolise the queue forever
MODE = "batched"        # "naive" | "batched" — override with MODE env var

# ── Request dataclass ─────────────────────────────────────────────────────────
@dataclass
class InferenceRequest:
    id: str
    prompt: str
    max_tokens: int
    future: asyncio.Future
    arrived_at: float = field(default_factory=time.perf_counter)

# ── Scheduler ─────────────────────────────────────────────────────────────────
class BatchScheduler:
    """
    Sits between the HTTP layer and the model.
    Requests arrive via enqueue(), get batched, and results are delivered
    back through each request's asyncio.Future.
    """

    def __init__(self, model, mode: str = MODE):
        import os
        self.model = model
        self.mode = os.environ.get("MODE", mode)
        self._queue: asyncio.Queue = asyncio.Queue()
        # One thread — the model is not safe for concurrent calls.
        self._executor = ThreadPoolExecutor(max_workers=1)
        self._task: Optional[asyncio.Task] = None

    async def start(self):
        self._task = asyncio.create_task(self._loop())
        print(f"[scheduler] started in {self.mode!r} mode")

    async def stop(self):
        if self._task:
            self._task.cancel()
        self._executor.shutdown(wait=False)

    async def enqueue(self, req: InferenceRequest):
        await self._queue.put(req)

    # ── Internal processing loop ──────────────────────────────────────────────

    async def _loop(self):
        while True:
            if self.mode == "naive":
                await self._process_naive()
            else:
                await self._process_batch()

    async def _process_naive(self):
        """
        Step 3: process one request at a time.
        Simple, predictable, but every request waits for the previous to finish.
        Under N concurrent requests, p99 latency ≈ N × avg_request_time.
        """
        req = await self._queue.get()
        await self._run(req)

    async def _process_batch(self):
        """
        Step 4: continuous batching loop.

        Wait for the first request, then open a short window to collect more.
        After BATCH_WINDOW_MS or MAX_BATCH_SIZE, close the window and fire.

        If the queue already has requests waiting when we start (high load),
        skip the window — no point waiting when work is already piled up.
        """
        first = await self._queue.get()
        batch = [first]

        # If queue is already non-empty, drain it immediately (under load)
        # If queue was empty, wait briefly for requests that are arriving together
        already_queued = not self._queue.empty()
        if already_queued:
            while not self._queue.empty() and len(batch) < MAX_BATCH_SIZE:
                batch.append(self._queue.get_nowait())
        else:
            deadline = time.monotonic() + BATCH_WINDOW_MS / 1000
            while time.monotonic() < deadline and len(batch) < MAX_BATCH_SIZE:
                try:
                    batch.append(self._queue.get_nowait())
                except asyncio.QueueEmpty:
                    await asyncio.sleep(0.001)

        print(f"[scheduler] firing batch of {len(batch)} request(s)")

        # Process the batch. Sequential here; parallel in production.
        for req in batch:
            await self._run(req)

    async def _run(self, req: InferenceRequest):
        """Run one request through the model, resolve its future."""
        queue_wait_ms = round((time.perf_counter() - req.arrived_at) * 1000, 1)
        loop = asyncio.get_event_loop()
        try:
            result = await loop.run_in_executor(
                self._executor,
                lambda r=req: generate(self.model, r.prompt, r.max_tokens),
            )
            result["queue_wait_ms"] = queue_wait_ms
            result["request_id"] = req.id
            self._log(req, result)
            req.future.set_result(result)
        except Exception as e:
            req.future.set_exception(e)

    def _log(self, req: InferenceRequest, result: dict):
        print(
            f"[{req.id[:8]}] "
            f"queue={result['queue_wait_ms']}ms "
            f"ttft={result['ttft_ms']}ms "
            f"decode={result['decode_ms']}ms "
            f"tokens={result['n_tokens']} "
            f"tok/s={result['tokens_per_sec']}"
        )
