"""The two models: YOLO finds objects, SAM draws their outlines."""
import threading

from fastapi import HTTPException
from PIL import Image

from core.settings import LOWEST_SCORE, MODEL_DIR

loaded = {}
model_lock = threading.Lock()        # one picture at a time


def load_model(name: str):
    """yolo26n finds things and names them. MobileSAM knows no names, but draws an exact outline around what is in a box."""
    if name not in loaded:
        try:
            from ultralytics import SAM, YOLO

            MODEL_DIR.mkdir(exist_ok=True)
            loaded[name] = YOLO(str(MODEL_DIR / "yolo26n.pt")) if name == "yolo" else SAM(str(MODEL_DIR / "mobile_sam.pt"))
        except Exception as error:   # no internet, no memory, package missing
            print("Model error:", repr(error))
            raise HTTPException(503, "The models could not be loaded. The first use needs internet (about 45 MB).")
    return loaded[name]


def run_yolo(image: Image.Image, wanted: list[str]) -> list[dict]:
    model = load_model("yolo")
    unknown = set(wanted) - set(model.names.values())
    if unknown:
        raise HTTPException(400, f"The model does not know \"{sorted(unknown)[0]}\". It knows: {', '.join(model.names.values())}.")
    numbers = [number for number, name in model.names.items() if name in wanted] or None
    boxes = model.predict(image, conf=LOWEST_SCORE, classes=numbers, verbose=False)[0].boxes
    return [{"label": model.names[int(label)], "score": round(score, 3), "box": [round(value, 1) for value in box]}
            for label, score, box in zip(boxes.cls.tolist(), boxes.conf.tolist(), boxes.xyxy.tolist())]


def run_sam(image: Image.Image, boxes: list[list[float]]) -> list[list]:
    """One outline (a list of points) for each box."""
    model = load_model("sam")

    def outlines(some_boxes) -> list:
        masks = model.predict(image, bboxes=some_boxes, conf=0.0, verbose=False)[0].masks
        return [] if masks is None else list(masks.xy)

    found = outlines(boxes)
    if len(found) != len(boxes):     # a mask was left out, so the order is not sure. Ask for each box alone.
        found = [(outlines([box]) or [[]])[0] for box in boxes]
    return [fewer_points(points) for points in found]


def fewer_points(points) -> list[list[float]]:
    """An outline has hundreds of points. Drop those that change the shape by less than 1.5 pixels."""
    import cv2
    import numpy as np

    if len(points) < 3:
        return []
    points = cv2.approxPolyDP(np.asarray(points, np.float32).reshape(-1, 1, 2), 1.5, True).reshape(-1, 2)
    return [[round(float(x), 1), round(float(y), 1)] for x, y in points]
