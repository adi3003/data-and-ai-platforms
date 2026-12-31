"""The model: photo in, names out."""
import io
import threading

from fastapi import HTTPException
from PIL import Image, ImageOps

from core.settings import MAX_PIXELS, MODEL_DIR

loaded = {}
model_lock = threading.Lock()


def load_model():
    """MobileNetV3 knows 1000 kinds of things. Returns the model, how to prepare a picture, and the names."""
    with model_lock:
        if "model" not in loaded:
            try:
                import torch
                from torchvision.models import MobileNet_V3_Large_Weights, mobilenet_v3_large

                weights = MobileNet_V3_Large_Weights.IMAGENET1K_V2
                model = mobilenet_v3_large()
                model.load_state_dict(weights.get_state_dict(progress=False, model_dir=str(MODEL_DIR)))
                device = "cuda" if torch.cuda.is_available() else "cpu"
                model = model.eval().to(device)
                with torch.inference_mode():     # the first run is slow, so do it now
                    model(torch.zeros(1, 3, 224, 224, device=device))
                loaded.update(model=model, device=device, prepare=weights.transforms(), names=weights.meta["categories"])
            except Exception as error:   # no internet, no memory, package missing
                print("Model error:", repr(error))
                raise HTTPException(503, "The model could not be loaded. The first use needs internet (about 21 MB).")
        return loaded


def read_photo(data: bytes):
    """Photo file -> numbers for the model."""
    try:
        image = Image.open(io.BytesIO(data), formats=["JPEG", "PNG", "WEBP", "BMP"])
        if image.width * image.height > MAX_PIXELS:
            raise HTTPException(413, "The photo is larger than 40 megapixels.")
        image.draft("RGB", (464, 464))   # the model sees 224 pixels, so a large JPEG is opened at a smaller size, which is much faster
        image = ImageOps.exif_transpose(image).convert("RGB")
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
        raise HTTPException(400, "This is not a photo that can be read. Use JPG, PNG, WebP or BMP.")
    return load_model()["prepare"](image)


def run_model(pictures: list) -> list[list[dict]]:
    """The five best names for each picture. All pictures go through the model in one step."""
    import torch

    tools = load_model()
    with torch.inference_mode():
        scores, numbers = tools["model"](torch.stack(pictures).to(tools["device"])).softmax(1).topk(5)
    return [[{"label": tools["names"][number], "score": round(score, 4)} for score, number in zip(*row)]
            for row in zip(scores.tolist(), numbers.tolist())]
