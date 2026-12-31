"""Invented payments."""
import numpy as np

from core.settings import CARDS, COUNTRIES, DAY, DAYS, HOUR, SHOPS


def make_payments(cards: int = CARDS, days: int = DAYS, seed: int = 1) -> dict[str, np.ndarray]:
    """Real payments are secret, so these are invented. Honest people also travel and sometimes buy something expensive.
    Otherwise the task would be far too easy."""
    dice = np.random.default_rng(seed)
    usual_shops = np.array([0.35, 0.22, 0.14, 0.12, 0.05, 0.08, 0.04])
    shop_factor = np.array([1.0, 0.8, 1.2, 2.0, 5.0, 6.0, 1.5])
    parts = []

    def add(card, time, amount, shop, country, online, fraud):
        count = len(time)
        parts.append([np.full(count, card), time, np.round(np.maximum(amount, 5), 2), shop, np.broadcast_to(country, count), online, np.full(count, fraud)])

    for card in range(cards):
        home, level = dice.choice(len(COUNTRIES), p=[0.6, 0.1, 0.08, 0.08, 0.07, 0.07]), dice.lognormal(6.3, 0.5)
        shops = dice.dirichlet(usual_shops * 12 + 0.05)
        count = dice.poisson(dice.uniform(0.3, 2.5) * days)
        time = dice.integers(0, days, count) * DAY + (np.clip(dice.normal(15, 4, count), 0, 23.9) * HOUR).astype(int)
        shop, country = dice.choice(len(SHOPS), count, p=shops), np.full(count, home)
        amount = level * shop_factor[shop] * dice.lognormal(0, 0.5, count) * np.where(dice.random(count) < 0.01, 6, 1)
        if dice.random() < 0.3:       # a trip: many payments in a new country, and all of them are fine
            start = dice.integers(0, days) * DAY
            country[(time >= start) & (time < start + dice.integers(3, 11) * DAY)] = dice.integers(len(COUNTRIES))
        add(card, time, amount, shop, country, dice.random(count) < 0.3, False)

        if dice.random() < 0.25:      # the card is stolen once
            count = dice.integers(3, 10)
            time = dice.integers(0, days * DAY - 8 * HOUR) + np.sort(dice.integers(0, dice.integers(1, 7) * HOUR, count))
            shop = dice.choice([4, 5, 6], count)
            amount = level * dice.uniform(3, 14, count)
            quiet = dice.random() < 0.2
            if quiet:                 # a careful thief: normal amounts in normal shops. Hardly anybody can find this.
                shop, amount = dice.choice(len(SHOPS), count, p=shops), level * dice.lognormal(0, 0.5, count)
            elif dice.random() < 0.5:
                amount[:2] = dice.uniform(10, 60, 2)   # two tiny payments first, to see if the card works
            add(card, time, amount, shop, home if quiet or dice.random() < 0.4 else dice.integers(len(COUNTRIES)), dice.random(count) < 0.8, True)

    names = ("card", "time", "amount", "shop", "country", "online", "fraud")
    columns = {name: np.concatenate(column) for name, column in zip(names, zip(*parts))}
    order = np.argsort(columns["time"], kind="stable")
    return {name: column[order] for name, column in columns.items()}
