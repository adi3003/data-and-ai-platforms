"""Which picture fits to the result?"""
import re


def column_kind(name: str, values: list) -> str:
    known = [value for value in values if value is not None]
    if not known:
        return "text"
    number = all(isinstance(value, (int, float)) and not isinstance(value, bool) for value in known)
    looks_like_time = re.search(r"(^|_)(year|month|week|day|hour)$", name) if number else all(re.fullmatch(r"\d{4}-\d\d(-\d\d)?", str(value)) for value in known)
    if looks_like_time and values == sorted(set(known)):   # without a gap, without doubles, and in the right order
        return "time"
    return "number" if number else "text"


def pick_chart(result: dict) -> dict:
    """The shape of the result decides, not the language model. So the same kind of answer always looks the same."""
    names, rows = result["columns"], result["rows"]
    if len(rows) == 1 and len(names) == 1:
        return {"kind": "number"}
    if len(rows) < 2:
        return {"kind": "table"}
    kinds = [column_kind(name, [row[i] for row in rows]) for i, name in enumerate(names)]
    numbers, texts, times = ([i for i, kind in enumerate(kinds) if kind == wanted] for wanted in ("number", "text", "time"))
    if times and numbers and not texts:
        return {"kind": "line", "x": [times[0]], "y": numbers[0]}
    if len(numbers) == 1 and texts and len(names) <= 3 and len(rows) <= 30:
        return {"kind": "bars", "x": texts + times, "y": numbers[0]}
    if len(numbers) == 2 and len(names) == 2 and len(rows) >= 5:
        return {"kind": "points", "x": [numbers[0]], "y": numbers[1]}
    return {"kind": "table"}
