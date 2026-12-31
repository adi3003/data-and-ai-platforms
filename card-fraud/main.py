"""Card fraud finder: learns from past payments, puts the most suspicious ones on top and says why."""
import argparse
import threading
import webbrowser

import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from core.features import build_features
from core.model import get_state, most_suspicious, reasons, state, team_result
from core.settings import CARDS, COUNTRIES, DAY, HERE, HOUR, SHOPS

app = FastAPI(title="Card Fraud Finder")


def payment_text(p: dict[str, np.ndarray], i: int) -> dict:
    time = int(p["time"][i])
    return {"card": int(p["card"][i]), "when": f"day {time // DAY + 1}, {time % DAY // HOUR:02d}:{time % HOUR // 60:02d}", "amount": float(p["amount"][i]),
            "shop": SHOPS[p["shop"][i]], "country": COUNTRIES[p["country"][i]], "online": bool(p["online"][i])}


@app.get("/api/overview")
def overview():
    s = get_state()
    later, budgets = s["later"], (5, 10, 20, 40)
    return {"payments": len(s["payments"]["time"]), "cards": CARDS, "tested": len(later["time"]), "frauds": int(later["fraud"].sum()),
            "first_test_day": int(later["time"].min() // DAY + 1), "last_test_day": int(later["time"].max() // DAY + 1), "average_precision": s["precision"],
            "model": [team_result(s["score"], later, per_day) for per_day in budgets],
            "largest_amounts": [team_result(later["amount"], later, per_day) for per_day in budgets],   # what a team does without a model
            "shops": SHOPS, "countries": COUNTRIES}


@app.get("/api/alerts")
def alerts(per_day: int = Query(10, ge=1, le=100), limit: int = Query(50, ge=1, le=300)):
    """The payments a team would check, the most suspicious first."""
    s = get_state()
    chosen = np.flatnonzero(most_suspicious(s["score"], s["later"]["time"] // DAY, per_day))
    top = chosen[np.argsort(-s["score"][chosen])][:limit]
    why = reasons(s["model"], s["later_rows"][top], s["normal"])
    return {**team_result(s["score"], s["later"], per_day),
            "alerts": [{**payment_text(s["later"], i), "reasons": text, "fraud": bool(s["later"]["fraud"][i])} for i, text in zip(top, why)]}


@app.get("/api/cards/{card}")
def card_history(card: int):
    """What is usual for this card, and its last payments."""
    p = get_state()["payments"]
    mine = np.flatnonzero((p["card"] == card) & ~p["fraud"])
    if not len(mine):
        raise HTTPException(404, f"There is no card with this number. Use 0 to {CARDS - 1}.")
    return {"card": card, "payments": len(mine), "usual_amount": round(float(np.median(p["amount"][mine])), 2),
            "country": COUNTRIES[np.bincount(p["country"][mine]).argmax()], "shop": SHOPS[np.bincount(p["shop"][mine]).argmax()],
            "last": [payment_text(p, i) for i in mine[::-1][:5]]}


class Payment(BaseModel):
    card: int
    amount: float = Field(gt=0, le=10_000_000)
    shop: str
    country: str
    online: bool = False
    hour: int = Field(15, ge=0, le=23)
    before: int = Field(0, ge=0, le=10)   # payments of the same kind within the last hour


@app.post("/api/score")
def score_payment(new: Payment):
    """Score a new payment on the day after the data ends."""
    s, (shop, country) = get_state(), (new.shop, new.country)
    if shop not in SHOPS or country not in COUNTRIES:
        raise HTTPException(400, "This shop or country is not in the list.")
    card_history(new.card)   # says 404 for an unknown card
    p, count = s["payments"], new.before + 1
    mine = (p["card"] == new.card) & ~p["fraud"]
    at = (p["time"].max() // DAY + 1) * DAY + new.hour * HOUR + HOUR // 2
    added = {"card": new.card, "time": at - np.arange(count)[::-1] * 5 * 60, "amount": new.amount, "shop": SHOPS.index(shop),
             "country": COUNTRIES.index(country), "online": new.online, "fraud": False}
    history = {name: np.concatenate([column[mine], np.broadcast_to(added[name], count)]) for name, column in p.items()}
    row = build_features(history)[-1:]                # the new payment is the last one
    score = s["model"].decision_function(row)[0]
    limit = np.sort(s["score"])[-10 * len(np.unique(s["later"]["time"] // DAY))]
    return {"more_suspicious_than": round(float((s["score"] < score).mean()), 4), "check": bool(score >= limit), "reasons": reasons(s["model"], row, s["normal"])[0]}


@app.get("/api/health")
def health():
    return {"status": "ok", "mode": "ready" if state else "trains at the first use", "model": "gradient boosting"}


@app.get("/")
def home():
    return FileResponse(HERE / "static" / "index.html")


app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=9204)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    url = f"http://127.0.0.1:{args.port}"
    if not args.no_browser:
        threading.Timer(1.5, webbrowser.open, [url]).start()
    print(f"Open {url}  (press Ctrl+C to stop)")
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
