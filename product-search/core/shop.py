"""The products: stored in SQLite, and kept in memory as one table of numbers for the search."""
import io
import sqlite3
import threading

import numpy as np
from PIL import Image, ImageOps

from core.drawings import sample_products
from core.embedding import compare_fairly, get_search
from core.settings import DB_FILE, MAX_PIXELS, PHOTO_SIZE


class BadPhoto(Exception):
    """The text is shown to the person."""


def open_photo(data: bytes, name: str) -> Image.Image:
    try:
        image = Image.open(io.BytesIO(data), formats=["JPEG", "PNG", "WEBP", "BMP"])
        if image.width * image.height > MAX_PIXELS:
            raise BadPhoto(f"{name} is larger than 40 megapixels.")
        image = ImageOps.exif_transpose(image).convert("RGB")   # phones save the rotation as a note, apply it
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
        raise BadPhoto(f"{name} is not a photo that can be read. Use JPG, PNG, WebP or BMP.")
    image.thumbnail((PHOTO_SIZE, PHOTO_SIZE))
    return image


def run_sql(sql: str, *values) -> list[tuple]:
    DB_FILE.parent.mkdir(exist_ok=True)
    db = sqlite3.connect(DB_FILE, timeout=30)
    try:
        with db:   # saves at the end, or undoes everything after an error
            db.execute("CREATE TABLE IF NOT EXISTS products(id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT, kind TEXT, price REAL, photo BLOB)")
            db.execute("CREATE TABLE IF NOT EXISTS vectors(product INTEGER, search TEXT, picture BLOB, name BLOB, PRIMARY KEY(product, search))")
            return db.execute(sql, values).fetchall()
    finally:
        db.close()


def add_product(name: str, kind: str, price: float | None, image: Image.Image) -> int:
    out = io.BytesIO()
    image.save(out, "JPEG", quality=88)
    return run_sql("INSERT INTO products(name, kind, price, photo) VALUES(?, ?, ?, ?) RETURNING id", name, kind, price, out.getvalue())[0][0]


def delete_product(product: int) -> bool:
    run_sql("DELETE FROM vectors WHERE product = ?", product)
    return bool(run_sql("DELETE FROM products WHERE id = ? RETURNING id", product))


def get_photo(product: int) -> bytes | None:
    found = run_sql("SELECT photo FROM products WHERE id = ?", product)
    return found[0][0] if found else None


def add_samples() -> list[int]:
    return [add_product(name, kind, price, image) for name, kind, price, image in sample_products()]


class Index:
    """All products with their numbers. For some thousand products a simple comparison with all of them takes
    a few milliseconds, so no vector database is needed."""

    def __init__(self):
        self.lock = threading.Lock()
        self.search = get_search("simple")
        self.products: list[dict] = []
        self.pictures = self.names = np.zeros((0, 1), np.float32)

    def refresh(self, search=None):
        """Read the products again and calculate the numbers that are still missing."""
        with self.lock:
            search = search or self.search
            missing = run_sql("SELECT id, name, photo FROM products WHERE id NOT IN (SELECT product FROM vectors WHERE search = ?)", search.name)
            for start in range(0, len(missing), 64):
                part = missing[start:start + 64]
                pictures = search.pictures([Image.open(io.BytesIO(photo)).convert("RGB") for _, _, photo in part])
                for (product, _, _), picture, name in zip(part, pictures, search.names([name for _, name, _ in part])):
                    run_sql("INSERT OR REPLACE INTO vectors VALUES(?, ?, ?, ?)", product, search.name,
                            picture.astype(np.float32).tobytes(), name.astype(np.float32).tobytes())
            rows = run_sql("SELECT id, products.name, kind, price, picture, vectors.name FROM products JOIN vectors ON product = id WHERE search = ? ORDER BY id", search.name)
            self.products = [{"id": row[0], "name": row[1], "kind": row[2], "price": row[3]} for row in rows]
            self.pictures, self.names = (np.stack([np.frombuffer(row[column], np.float32) for row in rows]) if rows else np.zeros((0, 1), np.float32)
                                         for column in (4, 5))
            self.search = search

    def find(self, text: str, image: Image.Image | None, photo_weight: float, kind: str, max_price: float | None, limit: int) -> list[dict]:
        """The best products. With a photo and words, `photo_weight` says how much the photo counts (0 to 1)."""
        with self.lock:
            if not self.products:
                return []
            scores = np.zeros(len(self.products), np.float32)
            if image is not None:
                scores += compare_fairly(self.pictures @ self.search.pictures([image])[0]) * (photo_weight if text else 1)
            if text:
                words = self.search.compare_words(text, [product["name"] for product in self.products], (self.pictures, self.names))
                scores += compare_fairly(words) * (1 - photo_weight if image is not None else 1)
            allowed = [i for i in np.argsort(-scores, kind="stable") if (not kind or self.products[i]["kind"] == kind)
                       and (max_price is None or (self.products[i]["price"] is not None and self.products[i]["price"] <= max_price))]
            return [{**self.products[i], "score": round(float(scores[i]), 3)} for i in allowed[:limit]]


index = Index()
