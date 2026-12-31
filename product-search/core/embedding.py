"""Turn pictures and words into lists of numbers. Similar things get similar numbers."""
import re
import threading

import numpy as np
from PIL import Image

from core.settings import MODEL_DIR

loaded = {}
model_lock = threading.Lock()


def unit(vectors) -> np.ndarray:
    """Bring every row to length 1. Then a simple product of two rows says how similar they are."""
    vectors = np.asarray(vectors, np.float32)
    return vectors / np.maximum(np.linalg.norm(vectors, axis=-1, keepdims=True), 1e-9)


class SimpleSearch:
    """Works at once and without a download. It compares colours and rough shapes, and looks for the words in the names."""
    name = "simple"

    def pictures(self, images: list[Image.Image]) -> np.ndarray:
        return np.stack([self.one_picture(image) for image in images])

    def one_picture(self, image: Image.Image) -> np.ndarray:
        hue, strength, light = np.moveaxis(np.asarray(image.resize((32, 32)).convert("HSV"), np.float32), -1, 0)
        colourful = strength > 80
        colours = np.histogram((hue[colourful] + 10) % 256, 12, (0, 256))[0]   # + 10, because red lies on both ends of the scale
        greys = np.histogram(light[~colourful], 3, (0, 256))[0]
        grey = np.asarray(image.resize((8, 8)).convert("L"), np.float32).ravel()
        return unit(np.concatenate([unit(np.append(colours, greys)), unit(grey - grey.mean()) * 0.7]))

    def compare_words(self, text: str, names: list[str], _) -> np.ndarray:
        """Part of the words of the question that are in the name of the product."""
        def words(line: str) -> set[str]:
            return {word.rstrip("s") for word in re.findall(r"\w+", line.lower())} - {"a", "an", "the", "with", "in", "for", "and", "of"}

        wanted = words(text)
        return np.array([len(wanted & words(name)) / max(len(wanted), 1) for name in names], np.float32)

    def names(self, names: list[str]) -> np.ndarray:
        return np.zeros((len(names), 1), np.float32)   # the words themselves are compared


class ClipSearch:
    """CLIP has learned from millions of pictures with their descriptions. Pictures and words land in the same space,
    so "something to drink from" is close to a picture of a mug."""
    name = "clip"

    def __init__(self):
        from fastembed import ImageEmbedding, TextEmbedding

        self.eyes = ImageEmbedding("Qdrant/clip-ViT-B-32-vision", cache_dir=str(MODEL_DIR))
        self.reader = TextEmbedding("Qdrant/clip-ViT-B-32-text", cache_dir=str(MODEL_DIR))

    def pictures(self, images: list[Image.Image]) -> np.ndarray:
        return unit(list(self.eyes.embed(images, batch_size=16)))

    def names(self, names: list[str]) -> np.ndarray:
        return unit(list(self.reader.embed(names, batch_size=64)))

    def compare_words(self, text: str, names: list[str], vectors: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
        """Compare the question with the picture and also with the name of each product."""
        question = unit(list(self.reader.embed([f"a photo of {text}"])))[0]
        pictures, names_as_numbers = vectors
        return (compare_fairly(pictures @ question) + compare_fairly(names_as_numbers @ question)) / 2


def compare_fairly(scores: np.ndarray) -> np.ndarray:
    """How far is each product above the average of the shop? Picture scores are around 0.7 and word scores around 0.2,
    so without this step the picture would always win when both are mixed."""
    return (scores - scores.mean()) / max(float(scores.std()), 1e-6)


def get_search(name: str):
    """The simple search is always there. CLIP is loaded once, when somebody switches it on."""
    with model_lock:
        if name not in loaded:
            loaded[name] = ClipSearch() if name == "clip" else SimpleSearch()
        return loaded[name]
