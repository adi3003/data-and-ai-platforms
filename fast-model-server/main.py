"""Fast model server: answers many requests at the same time by giving them to the model in batches."""
import argparse
import asyncio
import json
import subprocess
import sys
import threading
import time
import webbrowser
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from core.batching import BatchQueue
from core.classifier import load_model, loaded, read_photo
from core.measure import load_test
from core.settings import HERE, MAX_BATCH, MAX_BYTES

queues: dict[str, BatchQueue] = {}


@asynccontextmanager
async def lifespan(_: FastAPI):
    # The same code with a batch of 1 is the normal way to serve a model. So the comparison is fair.
    queues.update(single=BatchQueue(1), batch=BatchQueue(MAX_BATCH))
    workers = [asyncio.create_task(queue.work()) for queue in queues.values()]
    yield
    for worker in workers:
        worker.cancel()


app = FastAPI(title="Fast Model Server", lifespan=lifespan)


def find_queue(mode: str) -> BatchQueue:
    if mode not in queues:
        raise HTTPException(400, "The mode must be batch or single.")
    return queues[mode]


@app.post("/api/classify")
async def classify(file: UploadFile = File(...), mode: str = "batch"):
    queue, start = find_queue(mode), time.perf_counter()
    data = await file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "The file is larger than 15 MB.")
    picture = await asyncio.to_thread(read_photo, data)   # many photos can be opened at the same time
    best = await queue.ask(picture)
    return {"best": best, "ms": round((time.perf_counter() - start) * 1000, 1)}


class LoadTest(BaseModel):
    mode: str = "batch"
    clients: int = Field(16, ge=1, le=256)
    requests: int = Field(200, ge=1, le=5000)


test_lock = threading.Lock()


@app.post("/api/load-test")
def start_load_test(test: LoadTest):
    """Many visitors at once. They run in a second program: in this one they would slow down the server they measure."""
    queue = find_queue(test.mode)
    load_model()   # the download must not be part of the time
    if not test_lock.acquire(blocking=False):
        raise HTTPException(409, "Another load test is running. Please wait.")
    try:
        queue.sizes.clear()
        command = [sys.executable, str(HERE / "main.py"), "--port", str(server["port"]), "--load-test", test.mode,
                   "--clients", str(test.clients), "--requests", str(test.requests)]
        done = subprocess.run(command, capture_output=True, text=True, timeout=300)
        if done.returncode:
            print(done.stderr)
            raise HTTPException(500, "The load test did not work. The details are in the terminal.")
        sizes = list(queue.sizes)
        return {**json.loads(done.stdout.splitlines()[-1]), "average_batch": round(sum(sizes) / len(sizes), 1) if sizes else 0,
                "device": loaded.get("device", "")}
    except subprocess.TimeoutExpired:
        raise HTTPException(504, "The load test took longer than 5 minutes. Use fewer requests.")
    finally:
        test_lock.release()


@app.get("/api/health")
def health():
    return {"status": "ok", "mode": "local model", "model": "MobileNetV3 Large", "device": loaded.get("device", "not loaded yet"),
            "waiting": {name: queue.waiting.qsize() for name, queue in queues.items()}}


@app.get("/")
def home():
    return FileResponse(HERE / "static" / "index.html")


app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")
app.mount("/samples", StaticFiles(directory=HERE / "samples"), name="samples")

server = {"port": 9202}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=9202)
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--load-test", choices=["single", "batch"], help="do not start a server, but measure the one that is running")
    parser.add_argument("--clients", type=int, default=16)
    parser.add_argument("--requests", type=int, default=200)
    args = parser.parse_args()
    url = f"http://127.0.0.1:{args.port}"
    if args.load_test:
        print(json.dumps(asyncio.run(load_test(url, args.load_test, args.clients, args.requests))))
        return
    server["port"] = args.port
    if not args.no_browser:
        threading.Timer(1.5, webbrowser.open, [url]).start()
    print(f"Open {url}  (press Ctrl+C to stop)")
    # With many visitors the next photo on an open connection can come late. The default of 5 seconds would close it too early.
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning", timeout_keep_alive=60)


if __name__ == "__main__":
    main()
