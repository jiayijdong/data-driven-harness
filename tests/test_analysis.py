import pandas as pd

from harness.analysis import (
    PUBLISHED_ACCURACY,
    architecture,
    build_property_table,
    composition_family,
    load_reliability,
    retained_fields,
    run_analysis,
)
from harness.schema import FIELDS, NULL, STABILITY

from .fakes import example_record


def test_the_least_reliable_category_is_excluded():
    fields = retained_fields()
    stability = {field.name for field in FIELDS if field.category == STABILITY}
    assert not fields & stability
    assert len(fields) == 97 - len(stability)
    assert len(retained_fields(exclude_least_reliable=0)) == 97


def test_properties_from_an_excluded_category_are_dropped():
    records = pd.DataFrame([example_record()])
    assert "PCE_percent" in build_property_table(records).columns
    unreliable_jv = {**PUBLISHED_ACCURACY, "J-V Metrics": 10.0}
    table = build_property_table(records, unreliable_jv)
    assert "PCE_percent" not in table.columns and "Voc_V" not in table.columns
    assert "bandgap_eV" in table.columns


def test_architecture_and_composition_family():
    assert architecture("NIP") == "n-i-p" and architecture("p-i-n") == "p-i-n"
    assert architecture("4T tandem") == "other"
    assert composition_family("Cs0.05(FA0.83MA0.17)0.95Pb(I0.83Br0.17)3") == "CsFAMA"
    assert composition_family("FA0.85MA0.15PbI3") == "FAMA"
    assert composition_family("FAPbI3") == "FAPbI3"
    assert composition_family("CH3NH3PbI3") == "MAPbI3"
    assert composition_family("MAPbI3-xClx") == "other"
    assert composition_family("FASnI3") == "other"
    assert pd.isna(composition_family(NULL))


def test_run_analysis_writes_tables(tmp_path):
    records = pd.DataFrame(
        [
            example_record(),
            {**example_record(), "Cell_architecture": "PIN", "JV_measured_reverse_scan_PCE": "18.0 %",
             "Perovskite_surface_treatment_material": "PEAI"},
            {**example_record(), "JV_measured_reverse_scan_PCE": "23.3 %"},
        ]
    )
    reliability = tmp_path / "reliability.csv"
    pd.DataFrame(
        {"category": ["Overall", *PUBLISHED_ACCURACY], "accuracy_mean": [89.71, *PUBLISHED_ACCURACY.values()]}
    ).to_csv(reliability, index=False)
    assert load_reliability(reliability) == PUBLISHED_ACCURACY

    summaries = run_analysis(records, tmp_path / "analysis", load_reliability(reliability))
    by_architecture = summaries["pce_by_architecture"].set_index("architecture")
    assert by_architecture.loc["n-i-p", "devices"] == 2
    assert by_architecture.loc["n-i-p", "median"] == 22.3
    assert by_architecture.loc["p-i-n", "maximum"] == 18.0
    assert {path.name for path in (tmp_path / "analysis").iterdir()} == {
        "property_table.csv",
        "property_summary.csv",
        "pce_by_architecture.csv",
        "pce_by_composition_and_surface_treatment.csv",
    }
