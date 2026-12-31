"""Work on the labels."""
from PIL import Image

from core.models import model_lock, run_sam, run_yolo
from core.settings import MAX_OBJECTS, SAME_OBJECT


def overlap(a: list[float], b: list[float]) -> float:
    """Intersection over union: 0 for boxes that do not touch, 1 for the same box."""
    width, height = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    if width <= 0 or height <= 0:
        return 0.0
    both = width * height
    return both / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - both)


def drop_doubles(objects: list[dict]) -> list[dict]:
    """The model sometimes calls one thing "car" and also "truck". Keep only the name it is most sure of."""
    kept = []
    for item in sorted(objects, key=lambda item: -item["score"]):
        if all(overlap(item["box"], other["box"]) < SAME_OBJECT for other in kept):
            kept.append(item)
    return kept


def corners(box: list[float]) -> list[list[float]]:
    x1, y1, x2, y2 = box
    return [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]


def label_picture(image: Image.Image, wanted: list[str]) -> list[dict]:
    """Both models together: YOLO says what and where, SAM draws the outline."""
    with model_lock:
        objects = drop_doubles(run_yolo(image, wanted))[:MAX_OBJECTS]
        outlines = run_sam(image, [item["box"] for item in objects]) if objects else []
    return [{**item, "outline": outline if len(outline) >= 3 else corners(item["box"])} for item, outline in zip(objects, outlines)]


def doubt(objects: list[dict]) -> float:
    """How much a picture needs a person: 1 minus the lowest score. A picture without any object comes first,
    because the model may have missed something."""
    return round(1 - min((item["score"] or 1 for item in objects), default=0), 3)
