# Card Fraud Finder

Thousands of payments a day, and a team that can check ten of them. Which ten? This project learns from past payments, puts the most suspicious ones on top and says why they are there.

![The page](results/page.png)

## Run

```
pip install -r ../requirements.txt
python main.py
```

It opens http://127.0.0.1:9204. The first start makes the data and trains the model, which takes some seconds. No download and no graphics card is needed. Try **Fill in a thief**.

## How it works

1. **Invented payments.** 500 cards over 120 days. Real payments are secret, so `make_payments` invents them. To make it hard, honest people also travel and sometimes buy something expensive, and one thief in five behaves like a normal customer.
2. **Ten numbers for each payment**, for example: how many times the usual amount of this card, how many payments in the last hour, was the card ever used in this country?
3. **A model.** Gradient boosting from scikit-learn: many small decision trees, where each one repairs mistakes of those before it.
4. **The daily list.** The result is not "fraud or not", but an order. The team starts at the top and stops when the day is over.

### Three mistakes this project avoids

- **Looking into the future.** All ten numbers use only earlier payments of the card. If "average amount" included later payments, the test would look great and real use would fail. A test checks this: cut off the second half of the data, and no number in the first half may change.
- **A random split.** The model learns from the first 84 days and is tested on the days after them. With a random split, payments of the same theft would be in both parts.
- **"99% accuracy".** A program that always says "fine" also reaches 99%, because fraud is rare. So the page shows what counts: frauds found, money saved, and how many checks were for nothing. It also shows what you get without any model, by checking the largest amounts.

### Why is it on the list?

Each number of the payment is put back to a normal value, one after the other, and the payment is scored again. If it is much less suspicious then, this number was a reason. The idea is simple and works with every model.

## API

- `GET /api/overview` gives the results for 5, 10, 20 and 40 checks a day.
- `GET /api/alerts?per_day=10` gives the list with reasons.
- `POST /api/score` scores a new payment with `card`, `amount`, `shop`, `country`, `online`, `hour` and `before`.

## Files

```
main.py                 the web server
core/features.py        What is known at the moment of a payment, from its past only
core/model.py           Learn, test on later days, and explain
core/payments.py        Invented payments
core/settings.py        Folder and sizes of the invented data
static/                 the page
tests/                  the tests
results/                screenshots from the Kaggle run
```

## Results

The model learns from the first days and is tested on the later days. A bank can only check some payments each day, so the question is: how many frauds are among them?

| Data | Checks a day | Frauds found | Found by checking the largest amounts | Alarms that were right |
|---|---|---|---|---|
| invented payments of this project, 10 data sets | 10 | 74% (65 to 85%) | 10% | |
| public simulated payments, 2,145 frauds in 555,719 | 10 | 60% | 21% | 67% |
| | 20 | 83% | 41% | 46% |
| | 50 | 96% | 58% | 21% |
| real payments (ULB), 132 frauds in 112,717 | 50 | 37% | 0% | 98% |
| | 100 | 68% | 0% | 90% |
| | 200 | 78% | 0% | 52% |

The last three rows count most, because those are real payments from Europe. Only one day is left for the test there, and the columns have no names, so the reasons cannot be read by a person. Average precision: 0.88 for the simulated and 0.77 for the real payments.

## Limits

- The numbers on the page are for invented payments, and I wrote both the thieves and the model. They show that the method works, not how well it would do in a bank. The Kaggle run also tests it on two public data sets.
- When two numbers say almost the same, for example "amount" and "times the usual amount", changing only one of them can hide a reason.
- Thieves change their ways. A real system must be trained again and again, and its results must be watched.
