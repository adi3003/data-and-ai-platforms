"""Data analyst: ask questions about a CSV file and get a number, a chart or a table, with the SQL behind it."""
import argparse
import threading
import time
import webbrowser
from pathlib import Path

import uvicorn
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from core.charts import pick_chart
from core.llm import llm_ready, write_query
from core.sentences import explain
from core.settings import HERE, LLM_MODEL, MAX_BYTES, MAX_QUESTION
from core.suggestions import suggestions
from core.tables import get_table, open_table

app = FastAPI(title="Data Analyst")


class Question(BaseModel):
    table: str
    question: str


@app.post("/api/table")
def upload(file: UploadFile = File(...)):
    data = file.file.read(MAX_BYTES + 1)
    if not data.strip():
        raise HTTPException(400, "The file is empty.")
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "The file is larger than 50 MB.")
    opened = open_table(Path(file.filename or "table.csv").name, data)
    return {**opened, "suggestions": list(suggestions(get_table(opened["id"])))}


@app.post("/api/ask")
def ask(body: Question):
    table, question, start = get_table(body.table), " ".join(body.question.split()), time.perf_counter()
    if not question or len(question) > MAX_QUESTION:
        raise HTTPException(400, f"Please ask a question with at most {MAX_QUESTION} letters.")
    ready = suggestions(table).get(question)
    if ready:
        sql, result = ready, table.run(ready)
    elif llm_ready():
        sql, result = write_query(table, question)
    else:
        raise HTTPException(400, "Demo mode has no language model, so it can only answer the suggested questions.")
    chart = pick_chart(result)
    text, by = explain(question, result, chart)
    return {"question": question, "text": text, "text_by": by, "chart": chart, "sql": sql, **result, "seconds": round(time.perf_counter() - start, 2)}


@app.get("/api/health")
def health():
    return {"status": "ok", "mode": "llm" if llm_ready() else "demo", "model": LLM_MODEL if llm_ready() else ""}


@app.get("/")
def home():
    return FileResponse(HERE / "static" / "index.html")


app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")
app.mount("/samples", StaticFiles(directory=HERE / "samples"), name="samples")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=9203)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    url = f"http://127.0.0.1:{args.port}"
    if not args.no_browser:
        threading.Timer(1.5, webbrowser.open, [url]).start()
    print(f"Open {url}  (press Ctrl+C to stop)")
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
