"""Loading the structured database and selecting device subsets."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .schema import FIELD_NAMES, NULL, is_null
from .values import normalize_name, split_stack

SPIRO_OMETAD_SPELLINGS = frozenset({"spiroometad", "spiromeotad"})


def load_records(path: Path | str) -> pd.DataFrame:
    """Load device records as a table with the 97 schema columns.

    Accepts the released database (``.parquet`` or ``.jsonl.gz``, one flat
    record per line) and the records file written by ``harness annotate``
    (``{"paper_id": ..., "record": {...}}`` per line). Unreported values are
    the string ``"Null"``.
    """
    path = Path(path)
    if path.suffix == ".parquet":
        table = pd.read_parquet(path)
    else:
        rows = pd.read_json(path, lines=True, dtype=False)
        if "record" in rows.columns:
            table = pd.DataFrame([dict(record) for record in rows["record"]])
            table.index = rows["paper_id"].astype(str)
        else:
            table = rows
    missing = [name for name in FIELD_NAMES if name not in table.columns]
    if missing:
        raise ValueError(f"{path} lacks {len(missing)} schema columns, e.g. {missing[:3]}")
    table = table[list(FIELD_NAMES)]
    return table.apply(lambda column: column.map(lambda value: NULL if is_null(value) else str(value)))


def select_sno2_spiro(records: pd.DataFrame) -> pd.DataFrame:
    """Devices with an SnO2 electron-transport layer and a Spiro-OMeTAD hole-transport layer.

    A device qualifies if SnO2 occurs in its electron-transport stack and its
    hole-transport stack is Spiro-OMeTAD alone (any spelling or capitalization).
    """
    has_sno2 = records["ETL_stack_sequence"].map(
        lambda value: any("sno2" in normalize_name(layer) for layer in split_stack(value))
    )
    is_spiro = records["HTL_stack_sequence"].map(lambda value: normalize_name(value) in SPIRO_OMETAD_SPELLINGS)
    return records[has_sno2 & is_spiro]


def write_json(path: Path | str, payload: object) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
