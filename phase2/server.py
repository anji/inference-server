"""
Phase 2: FastAPI inference server with SSE streaming and a request queue.

Start with:  uvicorn phase2.server:app --reload --port 8000
Or:          python -m phase2.server
"""

import asyncio
import json
import sys
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

sys.path.insert(0, str(Path(__file__).parent.parent))
from phase1.infer import load_model, generate, warmup
from phase2.scheduler import BatchScheduler, InferenceRequest

# ── Config ───────────────────────────────────────────────────────────────────
import os
QUANTIZATION = os.environ.get("QUANTIZATION", "q4")

# ── App startup ───────────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    model = load_model(QUANTIZATION)
    warmup(model)
    app.state.scheduler = BatchScheduler(model)
    await app.state.scheduler.start()
    yield
    await app.state.scheduler.stop()

app = FastAPI(lifespan=lifespan)

# ── Request schema ────────────────────────────────────────────────────────────
class CompletionRequest(BaseModel):
    prompt: str
    max_tokens: int = 256

# ── Endpoints ─────────────────────────────────────────────────────────────────
@app.get("/health")
async def health():
    return {
        "status": "ok",
        "model": QUANTIZATION,
        "mode": app.state.scheduler.mode,
    }


@app.post("/v1/completions")
async def completions(body: CompletionRequest):
    """
    Non-streaming completion. Goes through the batch scheduler.
    Returns full text + timing breakdown (queue wait, prefill, decode).
    """
    req = InferenceRequest(
        id=str(uuid.uuid4()),
        prompt=body.prompt,
        max_tokens=body.max_tokens,
        future=asyncio.get_event_loop().create_future(),
    )
    await app.state.scheduler.enqueue(req)
    return await req.future


@app.post("/v1/completions/stream")
async def completions_stream(body: CompletionRequest):
    """
    SSE streaming completion. Bypasses the queue and runs directly.

    Key point: TTFT here is the time from request arrival to first token
    reaching the client. It will feel much lower than the non-streaming
    endpoint even though the total work is identical — the client starts
    reading before generation is done.

    SSE format: each event is "data: <json>\\n\\n"
    Final event: "data: [DONE]\\n\\n"
    """
    model = app.state.scheduler.model
    token_queue: asyncio.Queue = asyncio.Queue()
    loop = asyncio.get_event_loop()
    t_start = time.perf_counter()

    def run_inference():
        first_token = True
        for chunk in model.create_chat_completion(
            messages=[{"role": "user", "content": f"{body.prompt} /no_think"}],
            max_tokens=body.max_tokens,
            stream=True,
            temperature=0.0,
        ):
            token = chunk["choices"][0]["delta"].get("content", "")
            if not token:
                continue
            payload = {"token": token}
            if first_token:
                payload["ttft_ms"] = round((time.perf_counter() - t_start) * 1000, 1)
                first_token = False
            asyncio.run_coroutine_threadsafe(token_queue.put(payload), loop)
        asyncio.run_coroutine_threadsafe(token_queue.put(None), loop)  # sentinel

    threading.Thread(target=run_inference, daemon=True).start()

    async def sse():
        while True:
            item = await token_queue.get()
            if item is None:
                yield "data: [DONE]\n\n"
                break
            yield f"data: {json.dumps(item)}\n\n"

    return StreamingResponse(sse(), media_type="text/event-stream")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("phase2.server:app", host="0.0.0.0", port=8000, reload=False)
