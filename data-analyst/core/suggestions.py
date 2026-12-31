"""Questions that need no language model."""
import re

from core.tables import Table, quote


def suggestions(table: Table) -> dict[str, str]:
    """Good first questions for any table, with their SQL. They come only from the kinds of the columns."""
    groups = [c["name"] for c in table.columns if c["kind"] == "text" and 2 <= c["different"] <= 20]
    numbers = [c["name"] for c in table.columns if c["kind"] == "number" and c["different"] > 5
               and not re.search(r"(^|_)(id|no|number|code|year)$", c["name"])]
    dates = [c["name"] for c in table.columns if c["kind"] == "date"]
    questions = {}
    if groups:
        group = quote(groups[0])
        questions[f"How many rows are there for each {groups[0]}?"] = f"SELECT {group}, COUNT(*) AS number_of_rows FROM data WHERE {group} IS NOT NULL GROUP BY 1 ORDER BY 2 DESC"
    if groups and numbers:
        for group, number in zip(groups[-2:], numbers[-2:]):
            questions[f"What is the average {number} for each {group}?"] = (
                f"SELECT {quote(group)}, ROUND(AVG({quote(number)}), 2) AS {quote('average_' + number)} FROM data WHERE {quote(group)} IS NOT NULL GROUP BY 1 ORDER BY 2 DESC")
    if dates and numbers:
        day, number = quote(dates[0]), numbers[-1]
        questions[f"How did {number} change over the months?"] = (
            f"SELECT STRFTIME({day}, '%Y-%m') AS month, ROUND(AVG({quote(number)}), 2) AS {quote('average_' + number)} FROM data WHERE {day} IS NOT NULL GROUP BY 1 ORDER BY 1")
    if len(numbers) >= 2:
        a, b = numbers[0], numbers[-1]
        questions[f"How do {a} and {b} go together?"] = f"SELECT {quote(a)}, {quote(b)} FROM data WHERE {quote(a)} IS NOT NULL AND {quote(b)} IS NOT NULL"
    if numbers:
        questions[f"Which five rows have the highest {numbers[-1]}?"] = f"SELECT * FROM data ORDER BY {quote(numbers[-1])} DESC NULLS LAST LIMIT 5"
        questions[f"What is the average {numbers[0]}?"] = f"SELECT ROUND(AVG({quote(numbers[0])}), 2) AS {quote('average_' + numbers[0])} FROM data"
    return questions
