"""Number guard: every number the LLM writes must already appear in the facts it was given.

The brief's numbers are computed in Python. The LLM only writes prose around them.
This check catches the case where the prose invents, rounds or recomputes a number.
"""

import re

NUMBER = re.compile(r"(?<![A-Za-z])\d[\d,]*(?:\.\d+)?")


def numbers_in(text: str) -> set[float]:
    values = set()
    for match in NUMBER.findall(text):
        cleaned = match.replace(",", "").rstrip(".")
        try:
            values.add(float(cleaned))
        except ValueError:
            continue
    return values


def untraced_numbers(prose: str, facts: str) -> list[float]:
    """Numbers in prose that do not occur anywhere in facts."""
    allowed = numbers_in(facts)
    return sorted(n for n in numbers_in(prose) if n not in allowed)
