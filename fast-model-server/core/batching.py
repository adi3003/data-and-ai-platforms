"""The queue that makes batches."""
import asyncio
import time
from collections import deque

from fastapi import HTTPException

from core.classifier import run_model
from core.settings import MAX_WAIT, MAX_WAITING


class BatchQueue:
    """Requests that arrive at almost the same time go through the model together."""

    def __init__(self, max_batch: int):
        self.max_batch = max_batch
        self.waiting: asyncio.Queue = asyncio.Queue(maxsize=MAX_WAITING)
        self.sizes = deque(maxlen=1000)          # how many pictures were in the last batches

    async def ask(self, picture) -> list[dict]:
        """Put one picture into the queue and wait for its answer."""
        answer = asyncio.get_running_loop().create_future()
        try:
            self.waiting.put_nowait((picture, answer))
        except asyncio.QueueFull:
            # An honest "come back later" at once is better than an answer that comes much too late.
            raise HTTPException(503, "Too many requests are waiting. Please try again in a moment.", headers={"Retry-After": "1"})
        return await answer

    async def collect(self) -> list[tuple]:
        """Wait for the first request, then a very short time for more. If many are waiting already, there is no extra wait."""
        batch = [await self.waiting.get()]
        end = time.perf_counter() + MAX_WAIT
        while len(batch) < self.max_batch:
            if not self.waiting.empty():
                batch.append(self.waiting.get_nowait())
            elif time.perf_counter() < end:
                await asyncio.sleep(0.001)
            else:
                break
        return batch

    async def work(self):
        """Runs as long as the server. The model works in another thread, so new requests can still come in."""
        while True:
            batch = await self.collect()
            self.sizes.append(len(batch))
            try:
                results = await asyncio.to_thread(run_model, [picture for picture, _ in batch])
            except Exception as error:   # one broken batch must not stop the server
                print("Model error:", repr(error))
                results = [HTTPException(500, "The model could not work on this photo.")] * len(batch)
            for (_, answer), result in zip(batch, results):
                if answer.done():        # the person has closed the page
                    continue
                if isinstance(result, Exception):
                    answer.set_exception(result)
                else:
                    answer.set_result(result)
