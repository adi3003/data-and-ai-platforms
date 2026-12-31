"""The file becomes a table that can only be read."""
import math
import re
import tempfile
import threading
from collections import OrderedDict
from pathlib import Path
from uuid import uuid4

import duckdb
from fastapi import HTTPException

from core.errors import SqlProblem
from core.settings import MAX_COLUMNS, MAX_ROWS, MAX_SECONDS, MAX_TABLES

NUMBERS = re.compile(r"INT|DOUBLE|FLOAT|DECIMAL|REAL")
DATES = re.compile(r"DATE|TIMESTAMP")


def kind_of(sql_type: str) -> str:
    return "number" if NUMBERS.search(sql_type) else "date" if DATES.search(sql_type) else "text"


def quote(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def simple_names(names: list[str]) -> list[str]:
    """"Bill Length (mm)" -> bill_length_mm. Simple names lead to fewer mistakes in the SQL of a language model."""
    result = []
    for name in names:
        clean = re.sub(r"\W+", "_", name.strip().lower()).strip("_")[:60] or "column"
        number, unique = 2, clean
        while unique in result:
            unique, number = f"{clean}_{number}", number + 1
        result.append(unique)
    return result


class Table:
    """One CSV file in its own DuckDB database in memory."""

    def __init__(self, name: str, content: bytes):
        self.name, self.lock = name, threading.Lock()
        self.db = duckdb.connect(":memory:")
        try:
            self.load(content)
        except duckdb.Error as error:
            print("CSV error:", error)
            self.db.close()
            raise HTTPException(400, "This file could not be read as a CSV table. The first line must hold the column names.")
        # From here on the database cannot open files or web addresses, and nobody can switch that on again.
        self.db.execute("SET memory_limit = '1GB'; SET enable_external_access = false; SET lock_configuration = true")
        self.rows = self.db.execute("SELECT COUNT(*) FROM data").fetchone()[0]
        self.columns = [self.describe(name, sql_type) for name, sql_type, *_ in self.db.execute("DESCRIBE data").fetchall()]

    def load(self, content: bytes):
        folder = tempfile.TemporaryDirectory()
        with folder:
            path = Path(folder.name) / "table.csv"
            path.write_bytes(content)
            place = path.as_posix().replace("'", "''")
            self.db.execute(f"CREATE TABLE raw AS SELECT * FROM read_csv('{place}', header = true, sample_size = -1, nullstr = ['', 'NA', 'N/A', 'null'])")
        names = [row[0] for row in self.db.execute("DESCRIBE raw").fetchall()]
        if len(names) > MAX_COLUMNS:
            raise HTTPException(400, f"This table has more than {MAX_COLUMNS} columns.")
        pairs = ", ".join(f"{quote(old)} AS {quote(new)}" for old, new in zip(names, simple_names(names)))
        self.db.execute(f"CREATE TABLE data AS SELECT {pairs} FROM raw; DROP TABLE raw")

    def describe(self, name: str, sql_type: str) -> dict:
        """What a person or a language model must know about a column to ask good questions."""
        column = quote(name)
        missing, different, low, high = self.db.execute(
            f"SELECT COUNT(*) - COUNT({column}), COUNT(DISTINCT {column}), MIN({column}), MAX({column}) FROM data").fetchone()
        about = {"name": name, "kind": kind_of(sql_type), "type": sql_type, "missing": missing, "different": different}
        if about["kind"] == "text":
            common = self.db.execute(f"SELECT {column} FROM data WHERE {column} IS NOT NULL GROUP BY 1 ORDER BY COUNT(*) DESC, 1 LIMIT 8").fetchall()
            return {**about, "examples": [str(row[0])[:40] for row in common]}
        return {**about, "from": plain(low), "to": plain(high)}

    def run(self, sql: str) -> dict:
        """Run one SELECT. Everything else is refused before it starts."""
        try:
            statements = self.db.extract_statements(sql)
        except duckdb.Error as error:
            raise SqlProblem(str(error))
        if len(statements) != 1 or statements[0].type != duckdb.StatementType.SELECT:
            raise SqlProblem("Only one single SELECT statement is allowed.")
        with self.lock:
            clock = threading.Timer(MAX_SECONDS, self.db.interrupt)
            clock.start()
            try:
                cursor = self.db.execute(sql)
                columns, rows = [column[0] for column in cursor.description], cursor.fetchmany(MAX_ROWS + 1)
            except duckdb.InterruptException:
                raise SqlProblem(f"The query took longer than {MAX_SECONDS} seconds.")
            except duckdb.Error as error:
                raise SqlProblem(str(error))
            finally:
                clock.cancel()
        return {"columns": columns, "rows": [[plain(value) for value in row] for row in rows[:MAX_ROWS]], "cut": len(rows) > MAX_ROWS}


def plain(value):
    """A value that JSON knows. Dates become text like 2026-03-01."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    try:
        number = float(value)
        return round(number, 6) if math.isfinite(number) else None
    except (TypeError, ValueError):
        return str(value).removesuffix(" 00:00:00")


tables: OrderedDict[str, Table] = OrderedDict()   # the file that was used last is at the end


def open_table(name: str, content: bytes) -> dict:
    table, key = Table(name, content), uuid4().hex
    if not table.rows:
        raise HTTPException(400, "This table has no rows.")
    tables[key] = table
    while len(tables) > MAX_TABLES:
        tables.popitem(last=False)
    preview = table.run("SELECT * FROM data LIMIT 5")
    return {"id": key, "name": name, "rows": table.rows, "columns": table.columns, "preview": preview["rows"]}


def get_table(key: str) -> Table:
    if key not in tables:
        raise HTTPException(404, "This table is not open any more. Please load the file again.")
    tables.move_to_end(key)
    return tables[key]
