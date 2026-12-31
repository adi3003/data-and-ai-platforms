"""Product search: find things in a shop by a photo, by words, or by both together."""
import argparse
import threading
import time
import webbrowser
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles

from core.embedding import get_search
from core.settings import HERE, MAX_BYTES, MAX_FILES, MAX_PRODUCTS
from core.shop import BadPhoto, add_product, add_samples, delete_product, get_photo, index, open_photo, run_sql


@asynccontextmanager
async def lifespan(_: FastAPI):
    """An empty shop is boring, so the first start fills it with the sample products."""
    if not run_sql("SELECT 1 FROM products LIMIT 1"):
        add_samples()
    index.refresh()
    yield


app = FastAPI(title="Product Search", lifespan=lifespan)


def read_photo(file: UploadFile):
    name, data = Path(file.filename or "photo").name, file.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, f"{name} is larger than 15 MB.")
    try:
        return name, open_photo(data, name)
    except BadPhoto as problem:
        raise HTTPException(400, str(problem))


@app.post("/api/search")
def search(text: str = Form(""), file: UploadFile | None = File(None), photo_weight: float = Form(0.5, ge=0, le=1), kind: str = Form(""),
           max_price: float | None = Form(None), limit: int = Form(12, ge=1, le=100)):
    """Without a photo and without words this shows the first products."""
    text = " ".join(text.split())
    if len(text) > 200:
        raise HTTPException(400, "Please use at most 200 letters.")
    image, start = read_photo(file)[1] if file else None, time.perf_counter()
    return {"products": index.find(text, image, photo_weight, kind, max_price, limit), "search": index.search.name,
            "ms": round((time.perf_counter() - start) * 1000, 1)}


@app.post("/api/products")
def add_photos(files: list[UploadFile] = File(...), kind: str = Form(""), price: float | None = Form(None, ge=0)):
    """Add photos of your own products. The name of each file becomes the name of the product."""
    if len(files) > MAX_FILES:
        raise HTTPException(400, f"Please add at most {MAX_FILES} photos at once.")
    if len(index.products) + len(files) > MAX_PRODUCTS:
        raise HTTPException(400, f"This shop holds at most {MAX_PRODUCTS} products.")
    photos = [read_photo(file) for file in files]   # read all of them first, so that an upload is taken as a whole or not at all
    ids = [add_product(Path(name).stem.replace("_", " ").replace("-", " ")[:100], " ".join(kind.split())[:40], price, image) for name, image in photos]
    index.refresh()
    return {"ids": ids}


@app.get("/api/products/{product}/photo")
def photo(product: int):
    data = get_photo(product)
    if data is None:
        raise HTTPException(404, "There is no product with this number.")
    return Response(data, media_type="image/jpeg")


@app.delete("/api/products/{product}")
def remove(product: int):
    if not delete_product(product):
        raise HTTPException(404, "There is no product with this number.")
    index.refresh()
    return {"deleted": product}


@app.post("/api/search-with/{name}")
def choose_search(name: str):
    """Switch between the simple search and CLIP. The first time, CLIP is downloaded and looks at all products."""
    if name not in ("simple", "clip"):
        raise HTTPException(400, "The search must be simple or clip.")
    try:
        index.refresh(get_search(name))
    except Exception as error:   # no internet, no memory, package missing
        print("Model error:", repr(error))
        raise HTTPException(503, "The CLIP model could not be loaded. The first use needs internet (about 600 MB).")
    return health()


@app.get("/api/health")
def health():
    return {"status": "ok", "mode": index.search.name, "model": "CLIP ViT-B/32" if index.search.name == "clip" else "colours, shapes and words",
            "products": len(index.products), "kinds": sorted({product["kind"] for product in index.products if product["kind"]})}


@app.get("/")
def home():
    return FileResponse(HERE / "static" / "index.html")


app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=9205)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    url = f"http://127.0.0.1:{args.port}"
    if not args.no_browser:
        threading.Timer(1.5, webbrowser.open, [url]).start()
    print(f"Open {url}  (press Ctrl+C to stop)")
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
