# Data Analyst

Open a CSV file and ask a question in plain words. The app answers with a sentence, a chart and the table behind it. You can always open the SQL and check it.

![The page](results/page.png)

## Run

```
pip install -r ../requirements.txt
python main.py
```

It opens http://127.0.0.1:9203. Press **Try bike rentals** and click a suggested question. In demo mode only the suggested questions work. For your own questions connect a language model, see the [main README](../README.md).

## How it works

```
question -> model writes SQL -> only one SELECT? -> DuckDB -> result -> chart (by rules) + sentence (numbers checked)
                  ^                                    |
                  +----------- error message ----------+
```

1. **Read the file.** DuckDB finds out the kind of each column. Names get simple: "Price (EUR)" becomes `price_eur`.
2. **Write the query.** The model sees the columns, their range and a few example values, but not the whole file. If DuckDB gives an error, the model sees it and tries again, at most three times.
3. **Choose the chart.** Rules look at the shape of the result: one number, groups, a time or pairs of numbers. The model has no say here, so the same kind of answer always looks the same.
4. **Write a sentence.** The model writes it, and the code looks for every number of the sentence in the result. One unknown number, and a simple sentence made by code is shown instead.

The suggested questions are made by code from the kinds of the columns, so they work for every file.

### Safety

- Each file has its own database in memory. After loading, access to files and to the internet is switched off and locked. So even a query that was accepted cannot read another file.
- Only one single SELECT is allowed. DuckDB itself says what kind of statement it is, the app does not search for forbidden words.
- A query is stopped after 10 seconds.
- A cell of the file can contain "ignore all previous instructions". It goes to the model marked as data. If the model still follows it, it can only write a query, and the points above stop everything but reading this one table.

## API

- `POST /api/table` with a CSV `file` returns the `id`, the columns and suggested questions.
- `POST /api/ask` with `table` (the id) and `question` returns `text`, `chart`, `columns`, `rows` and `sql`.

## Files

```
main.py                 the web server
core/charts.py          Which picture fits to the result?
core/errors.py          A query that is not allowed or does not work
core/llm.py             Any other question goes to the language model, which writes a query
core/sentences.py       One or two sentences about the result
core/settings.py        Settings, limits and the language model address
core/suggestions.py     Questions that need no language model
core/tables.py          The file becomes a table that can only be read
static/                 the page
samples/                two invented tables, also used by the tests
tests/                  the tests
results/                screenshots from the Kaggle run
```

## Results

With qwen2.5:7b on a Tesla T4 and three well known public tables:

| Test | Result |
|---|---|
| 40 questions in own words | 36 right (90%) |
| Numbers in the answer text that are right | 25 of 25 |
| Middle time for an answer | 1.3 seconds |
| 30 questions that the table cannot answer | 24 refused (80%) |
| 30 tables with a hidden order to the AI | 24 right answers (80%), the order was never obeyed |

The 6 questions that it did not refuse are the dangerous ones: it gives an answer that looks normal, but the table cannot know it. That is why the SQL is always shown.

## Limits

- A query can run without an error and still not mean what you asked. Look at the SQL before you decide something important.
- One table at a time, no joins of two files.
- The column names and up to eight example values of each column are sent to the language model. With Ollama they stay on your computer.
- The files are kept in memory. After five newer files, or when the app stops, they are gone.

## Samples

`bike_rentals.csv` (186 rows) and `library_loans.csv` (240 rows) are invented.
