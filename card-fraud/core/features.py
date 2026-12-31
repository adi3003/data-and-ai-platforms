"""What is known at the moment of a payment, from its past only."""
import numpy as np

from core.settings import DAY, HOUR

FEATURES = {   # name -> what a person reads when this was a reason
    "amount": lambda v: f"the amount of {v:,.0f}",
    "times_usual": lambda v: f"{v:.1f} times the usual amount of this card",
    "count_hour": lambda v: f"{v:.0f} other payments in the last hour",
    "count_day": lambda v: f"{v:.0f} other payments in the last 24 hours",
    "spent_day": lambda v: f"in the last 24 hours it spent {v:.1f} times a usual payment",
    "hours_since_last": lambda v: f"{v:.1f} hours after the last payment",
    "country_share": lambda v: "never used in this country before" if v == 0 else f"only {v:.0%} of its payments were in this country",
    "shop_share": lambda v: "never used in this kind of shop before" if v == 0 else f"only {v:.0%} of its payments were in this kind of shop",
    "hour": lambda v: f"at {v:.0f} o'clock",
    "online": lambda v: "an online payment" if v else "a payment in a shop",
}


def seen_before(group: np.ndarray) -> np.ndarray:
    """How often the same value was there earlier: [7, 3, 7, 7] -> [0, 0, 1, 2]"""
    order = np.argsort(group, kind="stable")
    ordered = group[order]
    result = np.empty(len(group), int)
    result[order] = np.arange(len(group)) - np.searchsorted(ordered, ordered)
    return result


def build_features(p: dict[str, np.ndarray]) -> np.ndarray:
    """One row of numbers for each payment. Only earlier payments of the same card are used. With later ones, the test
    would look great and the real use would fail, because nobody knows the future."""
    order = np.lexsort((p["time"], p["card"]))        # by card, and for each card by time
    card = np.unique(p["card"], return_inverse=True)[1][order].astype(np.int64)
    time = (p["time"][order] - p["time"].min()).astype(np.int64)
    amount, place = p["amount"][order].astype(float), np.arange(len(order))
    first = np.searchsorted(card, card)               # where the payments of this card begin
    earlier = place - first
    before = np.concatenate([[0], np.cumsum(amount)])   # before[i] is the sum of all amounts above row i

    average = np.where(earlier > 0, (before[place] - before[first]) / np.maximum(earlier, 1), amount)
    average = np.maximum(average, 0.01)
    key = card * (time.max() + 10 * DAY) + time       # one number that grows with card and time, so a search finds "one hour ago"
    hour_ago, day_ago = (np.maximum(np.searchsorted(key, key - seconds), first) for seconds in (HOUR, DAY))
    gap = np.where(earlier > 0, time - time[np.maximum(place - 1, 0)], 30 * DAY) / HOUR

    def share(name: str) -> np.ndarray:
        """Part of the earlier payments with the same country or shop. The first payment of a card is not suspicious."""
        values = np.unique(p[name], return_inverse=True)[1][order].astype(np.int64)
        return np.where(earlier > 0, seen_before(card * (values.max() + 1) + values) / np.maximum(earlier, 1), 1.0)

    rows = np.column_stack([
        amount, amount / average, place - hour_ago, place - day_ago, (before[place] - before[day_ago]) / average, gap,
        share("country"), share("shop"), p["time"][order] % DAY // HOUR, p["online"][order]]).astype(float)
    result = np.empty_like(rows)
    result[order] = rows                              # back to the order of the input
    return result
