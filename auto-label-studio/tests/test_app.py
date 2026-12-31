import io
import zipfile

import pytest
import yaml
from fastapi.testclient import TestClient
from PIL import Image

import main
from core import labels

client = TestClient(main.app)
CAR = {"label": "car", "score": 0.9, "box": [10.0, 10.0, 50.0, 30.0]}
DOG = {"label": "dog", "score": 0.4, "box": [60.0, 40.0, 80.0, 60.0]}


@pytest.fixture(autouse=True)
def own_folder(tmp_path, replace):
    replace("DB_FILE", tmp_path / "data" / "labels.db")


@pytest.fixture
def models(replace):
    """Stand-ins for the two models. `found` holds the objects for the next pictures."""
    found = []
    replace("run_yolo", lambda image, wanted: [dict(item) for item in found.pop(0)])
    replace("run_sam", lambda image, boxes: [[[b[0], b[1]], [b[2], b[1]], [b[0], b[3]]] for b in boxes])
    return found


def photo(width=100, height=80, kind="JPEG", **options):
    out = io.BytesIO()
    Image.new("RGB", (width, height), "green").save(out, kind, **options)
    return out.getvalue()


def add(*names, data=None):
    reply = client.post("/api/pictures", files=[("files", (name, data or photo())) for name in names])
    assert reply.status_code == 200, reply.text
    return reply.json()["ids"]


def label(picture_id, classes=()):
    return client.post(f"/api/pictures/{picture_id}/label", json={"classes": list(classes)})


def save(picture_id, *objects):
    return client.put(f"/api/pictures/{picture_id}", json={"objects": list(objects)})


def export(**options):
    reply = client.get("/api/export", params=options)
    assert reply.status_code == 200, reply.text
    return zipfile.ZipFile(io.BytesIO(reply.content))


def test_home_and_health():
    assert "Auto Label Studio" in client.get("/").text
    assert client.get("/api/health").json()["status"] == "ok"


def test_the_least_sure_picture_comes_first(models):
    sure, unsure, empty, new = add("sure.jpg", "unsure.jpg", "empty.jpg", "new.jpg")
    models += [[CAR], [CAR, DOG], []]
    for picture_id in (sure, unsure, empty):
        assert label(picture_id).status_code == 200
    assert [p["id"] for p in client.get("/api/pictures").json()] == [empty, unsure, sure, new]
    save(empty)
    assert [p["id"] for p in client.get("/api/pictures").json()] == [unsure, sure, new, empty]   # checked ones go to the end


def test_two_names_for_one_thing_become_one(models):
    truck = {"label": "truck", "score": 0.5, "box": [11.0, 10.0, 50.0, 31.0]}
    models.append([truck, CAR, DOG])
    picture = label(add("street.jpg")[0]).json()
    assert [item["label"] for item in picture["objects"]] == ["car", "dog"]


def test_a_missing_outline_becomes_the_box(models, replace):
    replace("run_sam", lambda image, boxes: [[] for _ in boxes])
    models.append([CAR])
    assert label(add("a.jpg")[0]).json()["objects"][0]["outline"] == [[10, 10], [50, 10], [50, 30], [10, 30]]


def test_what_a_person_saved_is_never_changed_by_the_models(models):
    picture_id = add("a.jpg")[0]
    saved = save(picture_id, {"label": " my  cat ", "box": [30, 40, 10, 20]}).json()
    assert saved["status"] == "checked" and saved["objects"][0]["label"] == "my cat" and saved["objects"][0]["box"] == [10, 20, 30, 40]
    assert saved["objects"][0]["score"] is None and saved["doubt"] == 0
    assert label(picture_id).status_code == 400


def test_a_drawn_box_becomes_an_outline_with_a_tight_box(replace):
    seen = []
    replace("run_sam", lambda image, boxes: seen.extend(boxes) or [[[22, 21], [38, 25], [30, 39]]])
    found = client.post(f"/api/pictures/{add('a.jpg')[0]}/outline", json={"box": [45, 45, -5, 15]}).json()
    assert seen == [[0, 15, 45, 45]]   # sorted, and cut at the edge of the picture
    assert found == {"box": [22, 21, 38, 39], "outline": [[22, 21], [38, 25], [30, 39]]}


def test_the_export_has_the_right_numbers():
    first, second, third = add("my photo (1).jpg", "b.jpg", "c.jpg")
    save(first, {"label": "dog", "box": [10, 20, 30, 60]}, {"label": "bird: \"blue\"", "box": [0, 0, 100, 80], "outline": [[0, 0], [100, 0], [50, 80]]})
    save(second)
    pack = export()
    assert sorted(pack.namelist()) == ["data.yaml", "images/train/00002_b.jpg", "images/val/00001_my_photo_1_.jpg", "labels/train/00002_b.txt",
                                       "labels/val/00001_my_photo_1_.txt"]   # the third is not checked
    assert yaml.safe_load(pack.read("data.yaml")) == {"train": "images/train", "val": "images/val", "names": {0: 'bird: "blue"', 1: "dog"}}
    lines = pack.read("labels/val/00001_my_photo_1_.txt").decode().split("\n")
    assert lines == ["1 0.200000 0.500000 0.200000 0.500000", "0 0.500000 0.500000 1.000000 1.000000"]
    assert pack.read("labels/train/00002_b.txt") == b""   # a picture without objects is a valid example
    outlines = export(shape="outline").read("labels/val/00001_my_photo_1_.txt").decode().split("\n")
    assert outlines[1] == "0 0.000000 0.000000 1.000000 0.000000 0.500000 1.000000"


def test_an_empty_export_is_explained(models):
    assert client.get("/api/export").status_code == 400
    picture_id = add("a.jpg")[0]
    models.append([CAR])
    label(picture_id)
    assert client.get("/api/export").status_code == 400          # labelled, but not checked
    assert "data.yaml" in export(everything=True).namelist()


def test_the_rotation_note_of_a_phone_is_applied():
    note = Image.Exif()
    note[0x0112] = 6   # "turn me by 90 degrees"
    picture_id = add("phone.jpg", data=photo(100, 80, exif=note))[0]
    picture = client.get(f"/api/pictures/{picture_id}").json()
    assert (picture["width"], picture["height"]) == (80, 100)
    image = Image.open(io.BytesIO(client.get(f"/api/pictures/{picture_id}/image").content))
    assert image.size == (80, 100) and not image.getexif()


def test_overlap():
    assert labels.overlap([0, 0, 10, 10], [0, 0, 10, 10]) == 1 and labels.overlap([0, 0, 10, 10], [20, 20, 30, 30]) == 0
    assert labels.overlap([0, 0, 10, 10], [5, 0, 15, 10]) == pytest.approx(1 / 3)


@pytest.mark.parametrize("item", [
    {"label": "", "box": [1, 1, 9, 9]}, {"label": "x" * 41, "box": [1, 1, 9, 9]}, {"label": "cat", "box": [1, 1, 9]},
    {"label": "cat", "box": [5, 5, 6, 6]}, {"label": "cat", "box": [200, 200, 300, 300]}, {"label": "cat", "box": [1, 1, 9, 9], "outline": [[1, 2, 3]]}])
def test_labels_that_make_no_sense_are_refused(item):
    assert save(add("a.jpg")[0], item).status_code == 400


def test_bad_uploads(replace):
    def send(name, data):
        return client.post("/api/pictures", files=[("files", (name, data))]).status_code

    assert send("a.jpg", b"not a photo") == 400
    assert send("a.jpg", b"") == 400
    replace("MAX_PIXELS", 100)
    assert send("a.png", photo(kind="PNG")) == 413
    replace("MAX_BYTES", 10)
    assert send("a.jpg", photo()) == 413
    assert client.get("/api/pictures/99").status_code == 404
