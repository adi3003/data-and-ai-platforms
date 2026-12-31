"""Many visitors at once, to measure the server."""
import asyncio
import time

import httpx

from core.settings import HERE


def summary(times: list[float], refused: int, seconds: float) -> dict:
    """The middle time is what most people feel. The slowest 5% show what happens under pressure."""
    times = sorted(times)

    def at(part: float) -> float:
        return round(times[min(len(times) - 1, int(part * len(times)))] * 1000, 1) if times else 0

    return {"answered": len(times), "refused": refused, "per_second": round(len(times) / seconds, 1), "middle_ms": at(0.5), "slowest_5_percent_ms": at(0.95)}


async def load_test(url: str, mode: str, clients: int, count: int) -> dict:
    """Every client sends a photo, waits for the answer and sends the next one."""
    photos = [file.read_bytes() for file in sorted((HERE / "samples").glob("*.jpg"))]
    numbers, times, refused = iter(range(count)), [], 0

    async def client(http: httpx.AsyncClient):
        nonlocal refused
        for number in numbers:   # all clients take their numbers from the same list
            start = time.perf_counter()
            try:
                reply = await http.post(f"{url}/api/classify?mode={mode}", files={"file": ("photo.jpg", photos[number % len(photos)])})
            except httpx.TransportError:   # the connection was lost: for the visitor this is the same as a refused photo
                refused += 1
                continue
            if reply.status_code == 503:
                refused += 1
            else:
                reply.raise_for_status()
                times.append(time.perf_counter() - start)

    async with httpx.AsyncClient(timeout=120, limits=httpx.Limits(max_connections=clients), trust_env=False) as http:
        start = time.perf_counter()
        await asyncio.gather(*(client(http) for _ in range(clients)))
        return summary(times, refused, time.perf_counter() - start)
