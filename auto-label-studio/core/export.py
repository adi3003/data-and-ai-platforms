"""Files for the training of a YOLO model."""
import json
import re
import zipfile
from pathlib import Path

from core.storage import get_image


def yolo_line(number: int, item: dict, width: int, height: int, shape: str) -> str:
    """YOLO wants the class number and then positions from 0 to 1: middle and size of a box, or all points of an outline."""
    if shape == "outline":
        values = [value for x, y in item["outline"] for value in (x / width, y / height)]
    else:
        x1, y1, x2, y2 = item["box"]
        values = [(x1 + x2) / 2 / width, (y1 + y2) / 2 / height, (x2 - x1) / width, (y2 - y1) / height]
    return " ".join([str(number), *(f"{value:.6f}" for value in values)])


def write_export(target: Path, pictures: list[dict], shape: str):
    """A ZIP that YOLO can train with. Every fifth picture is for validation, so the training is tested on unseen pictures."""
    names = sorted({item["label"] for picture in pictures for item in picture["objects"]})
    with zipfile.ZipFile(target, "w") as pack:   # photos are packed already, so they are only stored
        for place, picture in enumerate(pictures):
            part = "val" if place % 5 == 0 and len(pictures) > 1 else "train"
            stem = f"{picture['id']:05d}_{re.sub(r'[^A-Za-z0-9-]+', '_', Path(picture['name']).stem)[:60]}"
            lines = [yolo_line(names.index(item["label"]), item, picture["width"], picture["height"], shape) for item in picture["objects"]]
            pack.writestr(f"images/{part}/{stem}.jpg", get_image(picture["id"]))
            pack.writestr(f"labels/{part}/{stem}.txt", "\n".join(lines))
        classes = "\n".join(f"  {number}: {json.dumps(name, ensure_ascii=False)}" for number, name in enumerate(names))
        pack.writestr("data.yaml", f"train: images/train\nval: images/{'val' if len(pictures) > 1 else 'train'}\nnames:\n{classes}\n")
