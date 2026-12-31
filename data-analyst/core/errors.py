"""A query that is not allowed or does not work."""


class SqlProblem(Exception):
    """The query is not allowed or does not work. The text tells the model what to change."""
