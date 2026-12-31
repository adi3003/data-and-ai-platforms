"""Pictures and labels in SQLite."""
import io
import json
import sqlite3

from fastapi import HTTPException
from PIL import Image, ImageOps

from core.labels import doubt
from core.settings import DB_FILE, MAX_PIXELS


def run_sql(sql: str, *values) -> list[dict]:
    DB_FILE.parent.mkdir(exist_ok=True)
    db = sqlite3.connect(DB_FILE, timeout=30)
    db.row_factory = sqlite3.Row
    try:
        with db:   # saves at the end, or undoes everything after an error
            db.execute("CREATE TABLE IF NOT EXISTS pictures(id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT, width INTEGER, height INTEGER, "
                       "status TEXT DEFAULT 'new', objects TEXT DEFAULT '[]', image BLOB)")
            return [dict(row) for row in db.execute(sql, values)]
    finally:
        db.close()


def get_picture(picture_id: int) -> dict:
    found = run_sql("SELECT id, name, width, height, status, objects FROM pictures WHERE id = ?", picture_id)
    if not found:
        raise HTTPException(404, "There is no picture with this number.")
    objects = json.loads(found[0]["objects"])
    return {**found[0], "objects": objects, "doubt": doubt(objects)}


def get_image(picture_id: int) -> bytes:
    get_picture(picture_id)
    return run_sql("SELECT image FROM pictures WHERE id = ?", picture_id)[0]["image"]


def open_photo(data: bytes, name: str) -> Image.Image:
    try:
        image = Image.open(io.BytesIO(data), formats=["JPEG", "PNG", "WEBP", "BMP"])
        if image.width * image.height > MAX_PIXELS:
            raise HTTPException(413, f"{name} is larger than 40 megapixels.")
        return ImageOps.exif_transpose(image).convert("RGB")   # phones save the rotation as a note, apply it
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
        raise HTTPException(400, f"{name} is not a photo that can be read. Use JPG, PNG, WebP or BMP.")


def add_picture(name: str, image: Image.Image) -> int:
    """Saved as a new JPEG, so notes in the file such as the GPS position do not end up in the data set."""
    out = io.BytesIO()
    image.save(out, "JPEG", quality=92)
    return run_sql("INSERT INTO pictures(name, width, height, image) VALUES(?, ?, ?, ?) RETURNING id", name, *image.size, out.getvalue())[0]["id"]
