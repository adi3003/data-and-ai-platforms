import numpy as np
import pytest
from fastapi.testclient import TestClient

import main
from core import features, model, settings
from core.payments import make_payments

client = TestClient(main.app)
NAMES = list(features.FEATURES)


def table(*rows):
    """Payments as (card, time, amount, shop, country, online)."""
    columns = zip(*rows)
    return {name: np.array(column) for name, column in zip(("card", "time", "amount", "shop", "country", "online"), columns)}


def feature(rows, name):
    return rows[:, NAMES.index(name)].tolist()


def test_home_and_health():
    assert "Card Fraud Finder" in client.get("/").text
    assert client.get("/api/health").json()["status"] == "ok"


def test_the_numbers_for_a_payment_by_hand():
    hour = settings.HOUR
    rows = features.build_features(table(
        (5, 0, 100, 0, 0, False), (9, 100, 999, 3, 3, True), (5, 2 * hour, 300, 0, 0, False), (5, int(2.5 * hour), 400, 1, 0, True), (5, 30 * hour, 50, 0, 2, False)))
    assert feature(rows, "times_usual") == pytest.approx([1, 1, 3, 2, 50 / (800 / 3)])   # compared with the average of all earlier payments
    assert feature(rows, "count_hour") == [0, 0, 0, 1, 0]
    assert feature(rows, "count_day") == [0, 0, 1, 2, 0]
    assert feature(rows, "spent_day") == pytest.approx([0, 0, 1, 2, 0])
    assert feature(rows, "hours_since_last") == pytest.approx([720, 720, 2, 0.5, 27.5])
    assert feature(rows, "country_share") == [1, 1, 1, 1, 0]                              # the last one is in a new country
    assert feature(rows, "shop_share") == pytest.approx([1, 1, 1, 0, 2 / 3])
    assert feature(rows, "hour") == [0, 0, 2, 2, 6] and feature(rows, "online") == [0, 1, 0, 1, 0]


def test_the_features_do_not_know_the_future():
    """The most common mistake in fraud models. The numbers of a payment may not change when later payments are added."""
    payments = make_payments(cards=30, days=40)
    all_rows, half = features.build_features(payments), len(payments["time"]) // 2
    assert np.allclose(features.build_features({name: column[:half] for name, column in payments.items()}), all_rows[:half])


def test_the_order_of_the_input_does_not_matter():
    payments = make_payments(cards=10, days=30)
    times, first = np.unique(payments["time"], return_index=True)   # without payments in the same second
    payments = {name: column[first] for name, column in payments.items()}
    mixed = np.random.default_rng(0).permutation(len(times))
    assert np.allclose(features.build_features({name: column[mixed] for name, column in payments.items()}), features.build_features(payments)[mixed])


def test_invented_payments():
    payments = make_payments(cards=200, days=60)
    assert (np.diff(payments["time"]) >= 0).all() and payments["amount"].min() >= 5
    assert 0.001 < payments["fraud"].mean() < 0.05   # rare, as in real life
    again = make_payments(cards=200, days=60)
    assert all((payments[name] == again[name]).all() for name in payments)


def test_seen_before_and_split():
    assert features.seen_before(np.array([7, 3, 7, 7])).tolist() == [0, 0, 1, 2]
    assert model.split_by_time(np.arange(11)).sum() == 7


def test_the_team_gets_the_most_suspicious_payments_of_each_day():
    score, day = np.array([0.9, 0.1, 0.8, 0.2, 0.3, 0.1]), np.array([0, 0, 0, 1, 1, 1])
    assert model.most_suspicious(score, day, 2).tolist() == [True, False, True, True, True, False]
    payments = {"time": day * settings.DAY, "fraud": np.array([1, 0, 0, 0, 1, 1], bool), "amount": np.array([10, 5, 5, 5, 70, 20])}
    result = model.team_result(score, payments, 1)
    assert (result["checked"], result["caught"], result["frauds"]) == (2, 2, 3) and result["money_share"] == 0.8 and result["alarms_right"] == 1


def test_the_model_is_better_than_checking_the_largest_amounts():
    overview = client.get("/api/overview").json()
    for smart, simple in zip(overview["model"], overview["largest_amounts"]):
        assert smart["caught"] > simple["caught"]
    assert overview["average_precision"] > 0.3   # without any skill it would be the share of frauds, about 0.01
    assert overview["first_test_day"] > 80       # tested only on later days


def test_alerts_are_sorted_and_have_reasons():
    result = client.get("/api/alerts?per_day=10&limit=20").json()
    assert len(result["alerts"]) == 20 and all(alert["reasons"] for alert in result["alerts"][:10])
    assert sum(alert["fraud"] for alert in result["alerts"]) > 10   # the top of the list is the best part


def test_try_a_payment():
    card = next(c for c in (client.get(f"/api/cards/{number}").json() for number in range(50)) if c["payments"] > 100)
    normal = {"card": card["card"], "amount": card["usual_amount"], "shop": card["shop"], "country": card["country"]}
    other = next(name for name in settings.COUNTRIES[::-1] if name != card["country"])
    thief = {**normal, "amount": card["usual_amount"] * 10, "shop": "electronics", "country": other, "online": True, "hour": 3, "before": 4}
    good, bad = client.post("/api/score", json=normal).json(), client.post("/api/score", json=thief).json()
    assert not good["check"] and bad["check"] and bad["more_suspicious_than"] > good["more_suspicious_than"]
    assert 1 <= len(bad["reasons"]) <= 3


def test_bad_requests():
    good = {"card": 1, "amount": 10, "shop": "fuel", "country": "India"}
    for change in ({"card": 9999}, {"card": -1}):
        assert client.post("/api/score", json={**good, **change}).status_code == 404
    for change in ({"shop": "casino"}, {"country": "Mars"}):
        assert client.post("/api/score", json={**good, **change}).status_code == 400
    for change in ({"amount": -5}, {"hour": 24}, {"before": 99}):
        assert client.post("/api/score", json={**good, **change}).status_code == 422
