"""The 18 expert descriptors used for property prediction, and the PCE target.

==========================  ===========  ==============================================
descriptor                  type         source field
==========================  ===========  ==============================================
A_site_FA, A_site_MA,       binary       Perovskite_composition_long_form
A_site_Cs, B_site_Pb,
B_site_Sn, X_site_I,
X_site_Br, X_site_Cl
bandgap_eV                  continuous   Perovskite_bandgap
absorber_thickness_nm       continuous   Perovskite_thickness
cell_area_cm2               continuous   Cell_area_measured
perovskite_additive         binary       Perovskite_additive_compound is reported
surface_treatment           binary       Perovskite_surface_treatment_material is reported
etl_additive                binary       ETL_additive_compound is reported
sequential_spin_coating     binary       Perovskite_deposition_sequential_spin_coating
substrate                   categorical  Cell_stack_sequence: ITO, FTO, other
etl_deposition_method       categorical  ETL_deposition_method: spin coating,
                                         chemical bath, vapor-phase or ALD, other
htl_deposition_atmosphere   categorical  HTL_deposition_synthesis_atmosphere: N2, air, other
==========================  ===========  ==============================================
"""

from __future__ import annotations

import math
import re
from typing import Any

import pandas as pd

from .schema import is_null
from .values import (
    first_reported,
    normalize_name,
    parse_area_cm2,
    parse_bandgap_ev,
    parse_percent,
    parse_thickness_nm,
    split_stack,
)

SPECIES = {
    "A_site_FA": "FA",
    "A_site_MA": "MA",
    "A_site_Cs": "Cs",
    "B_site_Pb": "Pb",
    "B_site_Sn": "Sn",
    "X_site_I": "I",
    "X_site_Br": "Br",
    "X_site_Cl": "Cl",
}

CONTINUOUS = ["bandgap_eV", "absorber_thickness_nm", "cell_area_cm2"]
BINARY = [*SPECIES, "perovskite_additive", "surface_treatment", "etl_additive", "sequential_spin_coating"]
CATEGORICAL = {
    "substrate": ["ITO", "FTO", "other"],
    "etl_deposition_method": ["spin coating", "chemical bath", "vapor-phase or ALD", "other"],
    "htl_deposition_atmosphere": ["N2", "air", "other"],
}
EXPERT_DESCRIPTORS = [*CONTINUOUS, *BINARY, *CATEGORICAL]

assert len(EXPERT_DESCRIPTORS) == 18

PCE_THRESHOLD = 20.0

# Spelled-out names and molecular formulas are rewritten to the usual abbreviations before tokenizing.
_SYNONYMS = [
    (re.compile(r"CH3NH3|H3CNH3|NH3CH3", re.I), "MA"),
    (re.compile(r"HC\(NH2\)2|CH\(NH2\)2|NH2CHNH2|\(NH2\)2CH|CH5N2", re.I), "FA"),
    (re.compile(r"methylammonium", re.I), "MA"),
    (re.compile(r"formamidinium", re.I), "FA"),
    (re.compile(r"c(?:a)?esium", re.I), "Cs"),
    (re.compile(r"\blead\b", re.I), "Pb"),
    (re.compile(r"\btin\b", re.I), "Sn"),
    (re.compile(r"iodide", re.I), "I"),
    (re.compile(r"bromide", re.I), "Br"),
    (re.compile(r"chloride", re.I), "Cl"),
]
# Longer organic-cation abbreviations are matched first so that DMA, PEA or TFA do not count as MA, EA or FA.
_ORGANIC = ["GUA", "PEA", "DMA", "PMA", "TFA", "SCN", "FA", "MA", "BA", "EA", "GA"]
_TOKEN = re.compile("|".join(_ORGANIC) + r"|[A-Z][a-z]|[A-Z]")


def composition_species(composition: Any) -> set[str] | None:
    """Chemical species named in a perovskite composition string; None if it is Null.

    ``"Cs0.05(FA0.83MA0.17)0.95Pb(I0.83Br0.17)3"`` gives ``{"Cs", "FA", "MA", "Pb", "I", "Br"}``.
    """
    if is_null(composition):
        return None
    text = str(composition)
    for pattern, abbreviation in _SYNONYMS:
        text = pattern.sub(abbreviation, text)
    return set(_TOKEN.findall(text))


def _species_flags(composition: Any) -> dict[str, float]:
    species = composition_species(composition)
    if species is None or not species & set(SPECIES.values()):
        return {name: math.nan for name in SPECIES}
    return {name: float(symbol in species) for name, symbol in SPECIES.items()}


def substrate(cell_stack: Any) -> str:
    """Transparent conductive oxide of the substrate, read from the first layers of the cell stack."""
    for layer in split_stack(cell_stack)[:2]:
        name = normalize_name(layer)
        if "fto" in name:
            return "FTO"
        if "ito" in name:
            return "ITO"
    return "other"


def etl_deposition_method(method: Any) -> str:
    first = first_reported(method)
    if first is None:
        return "other"
    text = first.lower()
    if "chemical bath" in text or re.search(r"\bcbd\b", text):
        return "chemical bath"
    if re.search(r"\bald\b|atomic layer|evaporat|sputter|vapor|vapour|\bcvd\b|\bpvd\b|e-beam|electron beam", text):
        return "vapor-phase or ALD"
    if "spin" in text:
        return "spin coating"
    return "other"


def htl_deposition_atmosphere(atmosphere: Any) -> str:
    first = first_reported(atmosphere)
    if first is None:
        return "other"
    text = first.lower()
    if "nitrogen" in text or re.search(r"\bn2\b", text):
        return "N2"
    if re.search(r"\bair\b|ambient", text):
        return "air"
    return "other"


def _reported(value: Any) -> float:
    return 0.0 if first_reported(value) is None else 1.0


def _boolean(value: Any) -> float:
    text = str(value).lower()
    if "true" in text:
        return 1.0
    if "false" in text:
        return 0.0
    return math.nan


def build_descriptors(records: pd.DataFrame) -> pd.DataFrame:
    """The 18 expert descriptors of each record. Unknown numeric and binary values are NaN."""
    rows = []
    for record in records.to_dict("records"):
        row: dict[str, Any] = {
            "bandgap_eV": parse_bandgap_ev(record["Perovskite_bandgap"]),
            "absorber_thickness_nm": parse_thickness_nm(record["Perovskite_thickness"]),
            "cell_area_cm2": parse_area_cm2(record["Cell_area_measured"]),
            **_species_flags(record["Perovskite_composition_long_form"]),
            "perovskite_additive": _reported(record["Perovskite_additive_compound"]),
            "surface_treatment": _reported(record["Perovskite_surface_treatment_material"]),
            "etl_additive": _reported(record["ETL_additive_compound"]),
            "sequential_spin_coating": _boolean(record["Perovskite_deposition_sequential_spin_coating"]),
            "substrate": substrate(record["Cell_stack_sequence"]),
            "etl_deposition_method": etl_deposition_method(record["ETL_deposition_method"]),
            "htl_deposition_atmosphere": htl_deposition_atmosphere(record["HTL_deposition_synthesis_atmosphere"]),
        }
        rows.append(row)
    return pd.DataFrame(rows, index=records.index, columns=EXPERT_DESCRIPTORS)


def pce_target(records: pd.DataFrame) -> pd.Series:
    """Reported PCE in percent: the reverse-scan value, else the forward-scan value, else NaN."""
    reverse = records["JV_measured_reverse_scan_PCE"].map(parse_percent)
    forward = records["JV_measured_forward_scan_PCE"].map(parse_percent)
    return reverse.fillna(forward).rename("PCE")
