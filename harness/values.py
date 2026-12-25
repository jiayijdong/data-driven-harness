"""Parsing of schema values (strings with units) into numbers and tokens."""

from __future__ import annotations

import math
import re
from typing import Any

from .schema import is_null

_NUMBER = re.compile(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?")
_SEPARATORS = re.compile(r"[\s\-‐‑–—_]+")


def parse_number(value: Any) -> float:
    """First number in ``value``; NaN if the value is Null or has no number."""
    if is_null(value):
        return math.nan
    match = _NUMBER.search(str(value).replace(",", ""))
    return float(match.group()) if match else math.nan


def _unit_text(value: Any) -> str:
    return str(value).lower().replace("μ", "u").replace("µ", "u")


def parse_percent(value: Any) -> float:
    """A percentage such as ``"17.01 %"``."""
    return parse_number(value)


def parse_fill_factor(value: Any) -> float:
    """Fill factor in percent; a bare fraction (``"0.73"``) is scaled to percent."""
    number = parse_number(value)
    if not math.isnan(number) and "%" not in str(value) and 0.0 < number <= 1.0:
        return number * 100.0
    return number


def parse_voltage_v(value: Any) -> float:
    number = parse_number(value)
    return number / 1000.0 if re.search(r"\bmv\b", _unit_text(value)) else number


def parse_bandgap_ev(value: Any) -> float:
    number = parse_number(value)
    return number / 1000.0 if re.search(r"\bmev\b", _unit_text(value)) else number


def parse_thickness_nm(value: Any) -> float:
    number = parse_number(value)
    unit = _unit_text(value)
    if re.search(r"\d\s*(um|micron|micrometer|micrometre)", unit):
        return number * 1e3
    if re.search(r"\d\s*mm\b", unit):
        return number * 1e6
    return number


def parse_area_cm2(value: Any) -> float:
    number = parse_number(value)
    unit = _unit_text(value)
    if re.search(r"\d\s*mm", unit):
        return number / 100.0
    return number


def normalize_name(value: Any) -> str:
    """Lower-case with spaces, hyphens and underscores removed, for name matching."""
    return _SEPARATORS.sub("", str(value)).lower()


def split_stack(value: Any) -> list[str]:
    """Entries of a ``/``-joined, substrate-to-top-contact value; empty if Null."""
    if is_null(value):
        return []
    return [part.strip() for part in str(value).split("/") if part.strip()]


def first_reported(value: Any) -> str | None:
    """First non-Null entry of a per-layer value, or None."""
    for part in split_stack(value):
        if not is_null(part):
            return part
    return None
