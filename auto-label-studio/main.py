"""Auto label studio: models draw the first labels on your photos, you check them, and you get a data set to train YOLO."""
import argparse
import io
import json
import threading
import webbrowser
from pathlib import Path

import uvicorn
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel

from core.export import write_export
from core.labels import corners, label_picture
from core.models import model_lock, run_sam
from core.settings import DB_FILE, HERE, MAX_BYTES, MAX_FILES, MAX_OBJECTS, MAX_PICTURES
from core.storage import add_picture, get_image, get_picture, open_photo, run_sql

app = FastAPI(title="Auto Label Studio")


class Box(BaseModel):
    box: list[float]


class Item(Box):
    label: str
    outline: list[list[float]] = []


class Labels(BaseModel):
    objects: list[Item]


class Wanted(BaseModel):
    classes: list[str] = []   # empty: all 80 things the model knows


def inside(value: float, end: int) -> float:
    return round(min(max(value, 0), end), 1)


def clean_box(box: list[float], picture: dict) -> list[float]:
    """Sort the corners and cut off what is outside of the picture."""
    if len(box) != 4:
        raise HTTPException(400, "A box needs 4 numbers.")
    (x1, x2), (y1, y2) = sorted((box[0], box[2])), sorted((box[1], box[3]))
    box = [inside(x1, picture["width"]), inside(y1, picture["height"]), inside(x2, picture["width"]), inside(y2, picture["height"])]
    if box[2] - box[0] < 2 or box[3] - box[1] < 2:
        raise HTTPException(400, "This box is too small or outside of the picture.")
    return box


def clean_item(item: Item, picture: dict) -> dict:
    label = " ".join(item.label.split())
    if not 1 <= len(label) <= 40:
        raise HTTPException(400, "Every object needs a name with at most 40 letters.")
    if any(len(point) != 2 for point in item.outline) or len(item.outline) > 2000:
        raise HTTPException(400, "An outline is a list of points [x, y].")
    box = clean_box(item.box, picture)
    outline = [[inside(x, picture["width"]), inside(y, picture["height"])] for x, y in item.outline]
    return {"label": label, "score": None, "box": box, "outline": outline if len(outline) >= 3 else corners(box)}   # no score: a person decided


@app.post("/api/pictures")
def add_pictures(files: list[UploadFile] = File(...)):
    if len(files) > MAX_FILES:
        raise HTTPException(400, f"Please add at most {MAX_FILES} photos at once.")
    if run_sql("SELECT COUNT(*) AS n FROM pictures")[0]["n"] + len(files) > MAX_PICTURES:
        raise HTTPException(400, f"This app holds at most {MAX_PICTURES} photos. Export and remove some first.")
    ids = []
    for file in files:
        name, data = Path(file.filename or "photo").name, file.file.read(MAX_BYTES + 1)
        if len(data) > MAX_BYTES:
            raise HTTPException(413, f"{name} is larger than 15 MB.")
        ids.append(add_picture(name, open_photo(data, name)))
    return {"ids": ids}


@app.post("/api/samples")
def add_samples():
    return {"ids": [add_picture(file.name, open_photo(file.read_bytes(), file.name)) for file in sorted((HERE / "samples").glob("*.jpg"))]}


@app.get("/api/pictures")
def list_pictures():
    """Unchecked pictures first, and among them those where the model was least sure."""
    pictures = [get_picture(row["id"]) for row in run_sql("SELECT id FROM pictures")]
    pictures.sort(key=lambda p: ({"labelled": 0, "new": 1, "checked": 2}[p["status"]], -p["doubt"], p["id"]))
    return [{**{key: p[key] for key in ("id", "name", "status", "doubt")}, "labels": [item["label"] for item in p["objects"]]} for p in pictures]


@app.get("/api/pictures/{picture_id}")
def one_picture(picture_id: int):
    return get_picture(picture_id)


@app.get("/api/pictures/{picture_id}/image")
def picture_file(picture_id: int):
    return Response(get_image(picture_id), media_type="image/jpeg")


@app.post("/api/pictures/{picture_id}/label")
def auto_label(picture_id: int, wanted: Wanted):
    """Let the models make the first labels."""
    if get_picture(picture_id)["status"] == "checked":
        raise HTTPException(400, "A person has checked this picture already. The models must not change it.")
    image = Image.open(io.BytesIO(get_image(picture_id)))
    objects = label_picture(image, [name.strip().lower() for name in wanted.classes if name.strip()])
    run_sql("UPDATE pictures SET status = 'labelled', objects = ? WHERE id = ? AND status != 'checked'", json.dumps(objects, ensure_ascii=False), picture_id)
    return get_picture(picture_id)


@app.post("/api/pictures/{picture_id}/outline")
def outline(picture_id: int, new: Box):
    """A person draws a rough box, SAM finds the exact outline in it."""
    box = clean_box(new.box, get_picture(picture_id))
    with model_lock:
        points = run_sam(Image.open(io.BytesIO(get_image(picture_id))), [box])[0]
    if len(points) < 3:
        return {"box": box, "outline": corners(box)}
    xs, ys = [x for x, _ in points], [y for _, y in points]
    return {"box": [min(xs), min(ys), max(xs), max(ys)], "outline": points}   # the box now fits the thing exactly


@app.put("/api/pictures/{picture_id}")
def save(picture_id: int, labels: Labels):
    """What a person saves always wins."""
    picture = get_picture(picture_id)
    if len(labels.objects) > MAX_OBJECTS:
        raise HTTPException(400, f"At most {MAX_OBJECTS} objects are allowed in one picture.")
    objects = [clean_item(item, picture) for item in labels.objects]
    run_sql("UPDATE pictures SET status = 'checked', objects = ? WHERE id = ?", json.dumps(objects, ensure_ascii=False), picture_id)
    return get_picture(picture_id)


@app.delete("/api/pictures/{picture_id}")
def delete(picture_id: int):
    get_picture(picture_id)
    run_sql("DELETE FROM pictures WHERE id = ?", picture_id)
    return {"deleted": picture_id}


@app.get("/api/export")
def export(shape: str = "box", everything: bool = False):
    if shape not in ("box", "outline"):
        raise HTTPException(400, "The shape must be box or outline.")
    states = ("checked", "labelled") if everything else ("checked",)
    pictures = [picture for row in run_sql("SELECT id FROM pictures ORDER BY id") if (picture := get_picture(row["id"]))["status"] in states]
    if not pictures:
        raise HTTPException(400, "There is no checked picture yet. Open a picture and press \"Correct, next\".")
    if not any(picture["objects"] for picture in pictures):
        raise HTTPException(400, "There is no object in these pictures, so there is nothing to train.")
    target = DB_FILE.parent / "data-set.zip"
    write_export(target, pictures, shape)
    return FileResponse(target, media_type="application/zip", filename="data-set.zip")


@app.get("/api/health")
def health():
    return {"status": "ok", "mode": "local models", "model": "yolo26n and MobileSAM"}


@app.get("/")
def home():
    return FileResponse(HERE / "static" / "index.html")


app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=9201)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    url = f"http://127.0.0.1:{args.port}"
    if not args.no_browser:
        threading.Timer(1.5, webbrowser.open, [url]).start()
    print(f"Open {url}  (press Ctrl+C to stop)")
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
