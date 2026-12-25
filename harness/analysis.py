"""Reliability-guided structure-property analysis.

Category-level reliability decides which schema fields enter the analysis:
the least reliable category (stability, in the published evaluation) is
excluded, and the device properties are read from the remaining fields. The
resulting tables describe reported champion devices; they are associations,
not causal effects of individual design choices.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Callable, Mapping

import pandas as pd

from .descriptors import composition_species, pce_target
from .metrics import OVERALL
from .schema import CELL, FABRICATION, FIELD_BY_NAME, FIELDS, JV, REFERENCE, STABILITY, STACK, SYNTHESIS, is_null
from .values import (
    first_reported,
    normalize_name,
    parse_area_cm2,
    parse_bandgap_ev,
    parse_fill_factor,
    parse_number,
    parse_voltage_v,
)

# Judge-assessed accuracy (%) of the gpt-5-mini annotator per category, mean of the two judges.
PUBLISHED_ACCURACY = {
    REFERENCE: 99.50,
    CELL: 93.33,
    STACK: 89.95,
    SYNTHESIS: 85.31,
    FABRICATION: 93.05,
    JV: 93.12,
    STABILITY: 70.31,
}

_OTHER_A_SITE = {"Rb", "K", "Na", "GA", "GUA", "PEA", "BA", "DMA", "EA", "PMA"}


def load_reliability(path: Path | str) -> dict[str, float]:
    """Category accuracy (%) from the table written by ``harness score``."""
    table = pd.read_csv(path)
    return {
        row["category"]: float(row["accuracy_mean"]) for _, row in table.iterrows() if row["category"] != OVERALL
    }


def retained_fields(reliability: Mapping[str, float] = PUBLISHED_ACCURACY, exclude_least_reliable: int = 1) -> set[str]:
    """Schema fields that remain after dropping the least reliable categories."""
    ranked = sorted(reliability, key=reliability.get)
    excluded = set(ranked[:exclude_least_reliable])
    return {field.name for field in FIELDS if field.category not in excluded}


def architecture(value: Any) -> Any:
    if is_null(value):
        return math.nan
    name = normalize_name(value)
    return {"nip": "n-i-p", "pin": "p-i-n"}.get(name, "other")


def composition_family(value: Any) -> Any:
    """CsFAMA, FAMA, FAPbI3, MAPbI3 or other, from the composition string."""
    species = composition_species(value)
    if species is None:
        return math.nan
    a_site = species & {"FA", "MA", "Cs"}
    if species & _OTHER_A_SITE or "Pb" not in species or "Sn" in species:
        return "other"
    if a_site == {"Cs", "FA", "MA"}:
        return "CsFAMA"
    if a_site == {"FA", "MA"}:
        return "FAMA"
    pure_iodide = "I" in species and not species & {"Br", "Cl"}
    if a_site == {"FA"} and pure_iodide:
        return "FAPbI3"
    if a_site == {"MA"} and pure_iodide:
        return "MAPbI3"
    return "other"


def _jv(metric: str, parse: Callable[[Any], float]) -> Callable[[pd.DataFrame], pd.Series]:
    def column(records: pd.DataFrame) -> pd.Series:
        reverse = records[f"JV_measured_reverse_scan_{metric}"].map(parse)
        return reverse.fillna(records[f"JV_measured_forward_scan_{metric}"].map(parse))

    return column


# Analysis variable -> (source fields, how to compute it from the records).
PROPERTIES: dict[str, tuple[tuple[str, ...], Callable[[pd.DataFrame], pd.Series]]] = {
    "publication_year": (("Ref_publication_year",), lambda r: r["Ref_publication_year"].map(parse_number)),
    "architecture": (("Cell_architecture",), lambda r: r["Cell_architecture"].map(architecture)),
    "active_area_cm2": (("Cell_area_measured",), lambda r: r["Cell_area_measured"].map(parse_area_cm2)),
    "bandgap_eV": (("Perovskite_bandgap",), lambda r: r["Perovskite_bandgap"].map(parse_bandgap_ev)),
    "composition_family": (
        ("Perovskite_composition_long_form",),
        lambda r: r["Perovskite_composition_long_form"].map(composition_family),
    ),
    "surface_treatment": (
        ("Perovskite_surface_treatment_material",),
        lambda r: r["Perovskite_surface_treatment_material"].map(lambda value: first_reported(value) is not None),
    ),
    "PCE_percent": (("JV_measured_reverse_scan_PCE", "JV_measured_forward_scan_PCE"), pce_target),
    "Voc_V": (("JV_measured_reverse_scan_Voc", "JV_measured_forward_scan_Voc"), _jv("Voc", parse_voltage_v)),
    "Jsc_mA_cm2": (("JV_measured_reverse_scan_Jsc", "JV_measured_forward_scan_Jsc"), _jv("Jsc", parse_number)),
    "FF_percent": (("JV_measured_reverse_scan_FF", "JV_measured_forward_scan_FF"), _jv("FF", parse_fill_factor)),
}


def build_property_table(
    records: pd.DataFrame, reliability: Mapping[str, float] = PUBLISHED_ACCURACY, exclude_least_reliable: int = 1
) -> pd.DataFrame:
    """Device properties computed only from fields of the retained categories."""
    allowed = retained_fields(reliability, exclude_least_reliable)
    columns = {
        name: compute(records).rename(name)
        for name, (sources, compute) in PROPERTIES.items()
        if all(source in allowed for source in sources)
    }
    return pd.DataFrame(columns, index=records.index)


def _pce_statistics(table: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    grouped = table.dropna(subset=["PCE_percent"]).groupby(by)["PCE_percent"]
    return grouped.agg(devices="count", median="median", mean="mean", maximum="max").reset_index()


def summarize(table: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Summary tables of the property table; a table is skipped if one of its variables was excluded."""
    summaries = {"property_summary": table.describe().T.rename_axis("property").reset_index()}
    groupings = {
        "pce_by_architecture": ["architecture"],
        "pce_by_composition_and_surface_treatment": ["composition_family", "surface_treatment", "publication_year"],
    }
    for name, by in groupings.items():
        if {"PCE_percent", *by} <= set(table.columns):
            summaries[name] = _pce_statistics(table, by)
    return summaries


def run_analysis(
    records: pd.DataFrame,
    out_dir: Path | str,
    reliability: Mapping[str, float] = PUBLISHED_ACCURACY,
    exclude_least_reliable: int = 1,
) -> dict[str, pd.DataFrame]:
    """Write the property table and its summaries to ``out_dir``."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    table = build_property_table(records, reliability, exclude_least_reliable)
    table.to_csv(out_dir / "property_table.csv", index_label="record")
    summaries = summarize(table)
    for name, summary in summaries.items():
        summary.to_csv(out_dir / f"{name}.csv", index=False)
    return summaries


assert all(source in FIELD_BY_NAME for sources, _ in PROPERTIES.values() for source in sources)
