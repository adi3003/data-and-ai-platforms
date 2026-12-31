"""Learn, test on later days, and explain."""
import threading

import numpy as np

from core.features import FEATURES, build_features
from core.payments import make_payments
from core.settings import DAY


def split_by_time(time: np.ndarray) -> np.ndarray:
    """True for the first 70% of the days. A random split would put payments of the same theft into both parts."""
    return time < time.min() + 0.7 * (time.max() - time.min())


def train(rows: np.ndarray, fraud: np.ndarray):
    """Boosting: many small decision trees, and each one repairs mistakes of those before it."""
    from sklearn.ensemble import HistGradientBoostingClassifier

    return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=40,
                                          l2_regularization=1.0, early_stopping=False, random_state=0).fit(rows, fraud)


def most_suspicious(score: np.ndarray, day: np.ndarray, per_day: int) -> np.ndarray:
    """True for the payments a team would check if it has time for `per_day` of them on each day."""
    order = np.lexsort((-score, day))
    ordered = day[order]
    chosen = np.empty(len(score), bool)
    chosen[order] = np.arange(len(score)) - np.searchsorted(ordered, ordered) < per_day
    return chosen


def team_result(score: np.ndarray, p: dict[str, np.ndarray], per_day: int) -> dict:
    """What a team finds. Nearly all payments are fine, so "99% right" would say nothing here."""
    chosen, fraud = most_suspicious(score, p["time"] // DAY, per_day), p["fraud"].astype(bool)
    caught = chosen & fraud
    return {"per_day": per_day, "checked": int(chosen.sum()), "caught": int(caught.sum()), "frauds": int(fraud.sum()),
            "caught_share": round(caught.sum() / max(fraud.sum(), 1), 3), "alarms_right": round(caught.sum() / max(chosen.sum(), 1), 3),
            "money_share": round(p["amount"][caught].sum() / max(p["amount"][fraud].sum(), 0.01), 3)}


def reasons(model, rows: np.ndarray, normal: np.ndarray) -> list[list[str]]:
    """Put one value back to normal and score again. If the payment is much less suspicious now, this value was a reason."""
    names, start = list(FEATURES), model.decision_function(rows)
    drops = np.empty(rows.shape)
    for column in range(rows.shape[1]):
        changed = rows.copy()
        changed[:, column] = normal[column]
        drops[:, column] = start - model.decision_function(changed)
    result = []
    for row, drop in zip(rows, drops):
        best = [column for column in np.argsort(-drop)[:3] if drop[column] > 0.3]
        result.append([FEATURES[names[column]](row[column]) for column in best])
    return result


state = {}
state_lock = threading.Lock()


def get_state() -> dict:
    """Make the data and train once, at the first use. This takes some seconds."""
    from sklearn.metrics import average_precision_score

    with state_lock:
        if not state:
            payments = make_payments()
            rows, past = build_features(payments), split_by_time(payments["time"])
            model = train(rows[past], payments["fraud"][past])
            later = {name: column[~past] for name, column in payments.items()}
            score = model.decision_function(rows[~past])
            state.update(payments=payments, model=model, later=later, later_rows=rows[~past], score=score,
                         normal=np.median(rows[past & ~payments["fraud"]], axis=0),
                         precision=round(float(average_precision_score(later["fraud"], score)), 3))
        return state
