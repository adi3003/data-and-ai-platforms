import io
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

import main
from core import drawings, embedding, shop

DESK = Path(__file__).parent / "images" / "desk.jpg"


@pytest.fixture
def client(replace, tmp_path):
    replace("DB_FILE", tmp_path / "data" / "shop.db")
    replace("index", shop.Index())
    with TestClient(main.app) as client:   # "with" fills the empty shop
        yield client


def picture(kind="mug", colour="red"):
    out = io.BytesIO()
    drawings.draw(kind, colour).save(out, "PNG")
    return out.getvalue()


def search(client, photo=None, **fields):
    reply = client.post("/api/search", data=fields, files={"file": ("photo.png", photo)} if photo else None)
    assert reply.status_code == 200, reply.text
    return reply.json()["products"]


def test_home_and_health(client):
    assert "Product Search" in client.get("/").text
    state = client.get("/api/health").json()
    assert state["products"] == 48 and state["mode"] == "simple" and state["kinds"] == sorted(drawings.KINDS)


def test_words_find_the_product(client):
    assert search(client, text="Red mugs")[0]["name"] == "red mug"
    names = [product["name"] for product in search(client, text="a yellow lamp", limit=3)]
    assert names[0] == "yellow lamp"


@pytest.mark.parametrize("kind, colour", [("mug", "red"), ("bag", "green"), ("chair", "black"), ("sock", "pink")])
def test_a_photo_finds_the_same_product(client, kind, colour):
    assert search(client, picture(kind, colour))[0]["name"] == f"{colour} {kind}"


def test_photo_and_words_together(client):
    """The photo says "bag", the words say "red"."""
    best = search(client, picture("bag", "blue"), text="red", photo_weight=0.5, limit=3)
    assert "red bag" in [product["name"] for product in best]
    assert search(client, picture("bag", "blue"), text="red", photo_weight=1)[0]["name"] == "blue bag"


def test_filters(client):
    cheap = search(client, text="red", max_price=300, limit=100)
    assert cheap and all(product["price"] <= 300 for product in cheap)
    assert {product["kind"] for product in search(client, text="red", kind="hat", limit=100)} == {"hat"}
    assert search(client, kind="car") == []


def test_own_products_are_added_and_removed(client):
    reply = client.post("/api/products", files=[("files", ("my_old-desk.jpg", DESK.read_bytes()))], data={"kind": "desk"})
    number = reply.json()["ids"][0]
    found = search(client, DESK.read_bytes())[0]
    assert (found["id"], found["name"], found["price"]) == (number, "my old desk", None)
    assert number not in [product["id"] for product in search(client, text="desk", max_price=99999, limit=100)]   # no price, so a price filter leaves it out
    photo = Image.open(io.BytesIO(client.get(f"/api/products/{number}/photo").content))
    assert max(photo.size) == 320   # kept small
    assert client.delete(f"/api/products/{number}").status_code == 200
    assert client.get(f"/api/products/{number}/photo").status_code == 404 and client.delete(f"/api/products/{number}").status_code == 404
    assert client.get("/api/health").json()["products"] == 48


def test_products_stay_after_a_restart(client):
    client.post("/api/products", files=[("files", ("desk.jpg", DESK.read_bytes()))])
    again = shop.Index()
    again.refresh()
    assert len(again.products) == 49


class FakeClip:
    """A stand-in for CLIP that knows only how red a picture is, and answers every question with "red"."""
    name = "clip"

    def pictures(self, images):
        return embedding.unit([[np.asarray(image, float)[..., 0].mean() - np.asarray(image, float)[..., 1].mean(), 100] for image in images])

    def names(self, names):
        return embedding.unit([[1 if "red" in name else -1, 1] for name in names])

    compare_words = embedding.ClipSearch.compare_words

    class reader:
        embed = staticmethod(lambda texts: [np.array([1.0, 0.0])])


def test_switching_to_clip_and_back(client, replace):
    replace("get_search", lambda name: FakeClip() if name == "clip" else embedding.SimpleSearch())
    assert client.post("/api/search-with/clip").json()["mode"] == "clip"
    assert all(product["name"].startswith("red") for product in search(client, text="warm colours", limit=5))
    assert client.post("/api/search-with/simple").json()["mode"] == "simple"
    assert client.post("/api/search-with/other").status_code == 400


def test_a_missing_model_is_explained(client, replace):
    def no_internet(name):
        raise OSError("no internet")

    replace("get_search", no_internet)
    assert client.post("/api/search-with/clip").status_code == 503
    assert client.get("/api/health").json()["mode"] == "simple" and search(client, text="red mug")   # the old search still works


def test_scores_are_compared_fairly():
    small, large = np.array([0.20, 0.21, 0.25]), np.array([0.70, 0.71, 0.75])
    assert np.allclose(embedding.compare_fairly(small), embedding.compare_fairly(large), atol=1e-4)
    assert embedding.compare_fairly(np.ones(3)).tolist() == [0, 0, 0]


def test_bad_uploads(client, replace):
    def add(data, name="a.jpg"):
        return client.post("/api/products", files=[("files", (name, data))]).status_code

    assert add(b"not a photo") == 400
    assert client.post("/api/search", data={"text": "x" * 201}).status_code == 400
    assert client.post("/api/search", data={"photo_weight": 3}).status_code == 422
    replace("MAX_PIXELS", 100)
    assert add(picture()) == 400
    replace("MAX_BYTES", 10)
    assert add(picture()) == 413
