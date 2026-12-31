import asyncio
import io
import time

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from PIL import Image

import main
from core import batching, classifier, measure


@pytest.fixture
def client(replace):
    """The server with a stand-in for the model: it answers with the size of the photo."""
    replace("read_photo", lambda data: Image.open(io.BytesIO(data)).size)
    replace("run_model", lambda pictures: [[{"label": f"{width}x{height}", "score": 1.0}] for width, height in pictures])
    with TestClient(main.app) as client:   # "with" starts the workers
        yield client


def photo(width=40, height=30):
    out = io.BytesIO()
    Image.new("RGB", (width, height), "red").save(out, "JPEG")
    return out.getvalue()


def test_home_and_health(client):
    assert "Fast Model Server" in client.get("/").text
    assert client.get("/api/health").json()["waiting"] == {"single": 0, "batch": 0}


@pytest.mark.parametrize("mode", ["single", "batch"])
def test_one_photo(client, mode):
    reply = client.post(f"/api/classify?mode={mode}", files={"file": ("a.jpg", photo())})
    assert reply.json()["best"] == [{"label": "40x30", "score": 1.0}]


def test_unknown_mode_and_large_file(client, replace):
    assert client.post("/api/classify?mode=other", files={"file": ("a.jpg", photo())}).status_code == 400
    replace("MAX_BYTES", 10)
    assert client.post("/api/classify", files={"file": ("a.jpg", photo())}).status_code == 413


def test_a_broken_batch_does_not_stop_the_server(client, replace):
    good = classifier.run_model
    replace("run_model", lambda pictures: 1 / 0)
    assert client.post("/api/classify", files={"file": ("a.jpg", photo())}).status_code == 500
    replace("run_model", good)
    assert client.post("/api/classify", files={"file": ("a.jpg", photo())}).status_code == 200


def run_queue(replace, count, max_batch, model=lambda pictures: [picture * 10 for picture in pictures]):
    """Ask `count` questions at the same moment. Returns the answers and the sizes of the batches."""
    replace("run_model", model)

    async def play():
        queue = batching.BatchQueue(max_batch)
        worker = asyncio.create_task(queue.work())
        answers = await asyncio.gather(*(queue.ask(number) for number in range(count)), return_exceptions=True)
        worker.cancel()
        return answers, list(queue.sizes)

    return asyncio.run(play())


def test_requests_become_batches_and_everybody_gets_the_own_answer(replace):
    answers, sizes = run_queue(replace, 70, 32)
    assert answers == [number * 10 for number in range(70)]
    assert sizes == [32, 32, 6]
    assert run_queue(replace, 5, 1)[1] == [1] * 5


def test_a_full_queue_says_no_at_once(replace):
    replace("MAX_WAITING", 4)
    answers, _ = run_queue(replace, 10, 32)
    refused = [answer for answer in answers if isinstance(answer, HTTPException)]
    assert len(refused) == 6 and all(answer.status_code == 503 for answer in refused)


def test_a_person_who_left_does_not_disturb_the_others(replace):
    replace("run_model", lambda pictures: time.sleep(0.05) or pictures)

    async def play():
        queue = batching.BatchQueue(8)
        worker = asyncio.create_task(queue.work())
        leaving, staying = asyncio.create_task(queue.ask("a")), asyncio.create_task(queue.ask("b"))
        await asyncio.sleep(0.02)
        leaving.cancel()
        assert await staying == "b" and await queue.ask("c") == "c"   # the worker is still alive
        worker.cancel()

    asyncio.run(play())


def test_summary_of_a_load_test():
    result = measure.summary([number / 1000 for number in range(1, 101)], 3, 2)
    assert result == {"answered": 100, "refused": 3, "per_second": 50.0, "middle_ms": 51.0, "slowest_5_percent_ms": 96.0}
    assert measure.summary([], 5, 1)["middle_ms"] == 0


def test_files_that_are_no_photo_are_refused():
    with pytest.raises(HTTPException) as problem:
        classifier.read_photo(b"no photo")
    assert problem.value.status_code == 400


def test_load_test_limits(client):
    assert client.post("/api/load-test", json={"clients": 100000}).status_code == 422
    assert client.post("/api/load-test", json={"mode": "other"}).status_code == 400
