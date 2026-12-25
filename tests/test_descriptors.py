import math

import pandas as pd
import pytest

from harness.dataset import load_records, select_sno2_spiro
from harness.descriptors import (
    EXPERT_DESCRIPTORS,
    build_descriptors,
    composition_species,
    etl_deposition_method,
    htl_deposition_atmosphere,
    pce_target,
    substrate,
)
from harness.schema import FIELD_NAMES, NULL
from harness.values import parse_area_cm2, parse_number, parse_thickness_nm, parse_voltage_v

from .fakes import example_record


def records(*overrides):
    return pd.DataFrame([{**example_record(), **override} for override in overrides])


@pytest.mark.parametrize(
    "composition, expected",
    [
        ("MAPbI3", {"MA", "Pb", "I"}),
        ("Cs0.05(FA0.83MA0.17)0.95Pb(I0.83Br0.17)3", {"Cs", "FA", "MA", "Pb", "I", "Br"}),
        ("CH3NH3PbI3-xClx", {"MA", "Pb", "I", "Cl"}),
        ("HC(NH2)2SnI3", {"FA", "Sn", "I"}),
        ("CsPbI2Br", {"Cs", "Pb", "I", "Br"}),
        ("formamidinium lead iodide", {"FA", "Pb", "I"}),
    ],
)
def test_composition_species(composition, expected):
    assert composition_species(composition) & {"FA", "MA", "Cs", "Pb", "Sn", "I", "Br", "Cl"} == expected


def test_longer_cation_names_are_not_mistaken_for_ma_or_fa():
    assert "MA" not in composition_species("DMAPbI3")
    assert composition_species("PEA2MA4Pb5I16") >= {"PEA", "MA", "Pb", "I"}
    assert composition_species(NULL) is None


def test_values_with_units():
    assert parse_number("17.01 %") == 17.01
    assert parse_number("~500 nm") == 500
    assert math.isnan(parse_number(NULL))
    assert parse_thickness_nm("0.6 μm") == pytest.approx(600)
    assert parse_area_cm2("9 mm2") == pytest.approx(0.09)
    assert parse_area_cm2("0.09 cm^2") == pytest.approx(0.09)
    assert parse_voltage_v("1180 mV") == pytest.approx(1.18)


def test_categorical_descriptors():
    assert substrate("Glass/FTO/SnO2/Perovskite/Spiro-OMeTAD/Au") == "FTO"
    assert substrate("ITO/SnO2/Perovskite/Spiro-OMeTAD/Ag") == "ITO"
    assert substrate("PET/AgNW/SnO2/Perovskite/Spiro-OMeTAD/ITO") == "other"
    assert substrate(NULL) == "other"
    assert etl_deposition_method("Spin-coating/Spin-coating") == "spin coating"
    assert etl_deposition_method("Chemical bath deposition (CBD)") == "chemical bath"
    assert etl_deposition_method("ALD/Spin-coating") == "vapor-phase or ALD"
    assert etl_deposition_method("Null/Spin-coating") == "spin coating"
    assert etl_deposition_method("Blade coating") == "other"
    assert htl_deposition_atmosphere("Nitrogen (glovebox)") == "N2"
    assert htl_deposition_atmosphere("Dry air") == "air"
    assert htl_deposition_atmosphere("Argon") == "other"
    assert htl_deposition_atmosphere(NULL) == "other"


def test_build_descriptors_gives_the_18_expert_descriptors():
    table = build_descriptors(
        records(
            {
                "Perovskite_bandgap": "1.55 eV",
                "Perovskite_thickness": "500 nm",
                "Cell_area_measured": "0.09 cm2",
                "Perovskite_additive_compound": "MACl",
                "Perovskite_deposition_sequential_spin_coating": "True",
                "ETL_deposition_method": "Spin-coating",
                "HTL_deposition_synthesis_atmosphere": "Air",
            },
            {"Perovskite_composition_long_form": NULL},
        )
    )
    assert list(table.columns) == EXPERT_DESCRIPTORS and len(EXPERT_DESCRIPTORS) == 18
    first, second = table.iloc[0], table.iloc[1]
    assert (first["A_site_FA"], first["A_site_Cs"], first["B_site_Sn"], first["X_site_Cl"]) == (1, 1, 0, 0)
    assert (first["bandgap_eV"], first["absorber_thickness_nm"], first["cell_area_cm2"]) == (1.55, 500, 0.09)
    assert (first["perovskite_additive"], first["surface_treatment"], first["etl_additive"]) == (1, 0, 0)
    assert first["sequential_spin_coating"] == 1
    assert (first["substrate"], first["etl_deposition_method"], first["htl_deposition_atmosphere"]) == (
        "FTO", "spin coating", "air")
    assert math.isnan(second["A_site_FA"]) and math.isnan(second["bandgap_eV"])
    assert math.isnan(second["sequential_spin_coating"])


def test_subset_selection_and_target():
    table = records(
        {},
        {"ETL_stack_sequence": "c-TiO2/SnO2", "HTL_stack_sequence": "spiro-MeOTAD"},
        {"ETL_stack_sequence": "TiO2"},
        {"HTL_stack_sequence": "Spiro-OMeTAD/MoO3"},
        {"JV_measured_reverse_scan_PCE": NULL, "JV_measured_forward_scan_PCE": "19.5 %"},
        {"JV_measured_reverse_scan_PCE": NULL},
    )
    assert list(select_sno2_spiro(table).index) == [0, 1, 4, 5]
    target = pce_target(table)
    assert target[0] == 21.3 and target[4] == 19.5 and math.isnan(target[5])


def test_load_records_reads_flat_and_pipeline_files(tmp_path):
    flat = records({}, {"Perovskite_bandgap": None})
    flat["_source_file"] = "provenance"
    flat.to_json(tmp_path / "database.jsonl.gz", orient="records", lines=True)
    loaded = load_records(tmp_path / "database.jsonl.gz")
    assert list(loaded.columns) == list(FIELD_NAMES)
    assert loaded.loc[1, "Perovskite_bandgap"] == NULL

    pipeline_rows = pd.DataFrame({"paper_id": ["paper-a"], "record": [example_record()]})
    pipeline_rows.to_json(tmp_path / "records.jsonl", orient="records", lines=True)
    loaded = load_records(tmp_path / "records.jsonl")
    assert list(loaded.index) == ["paper-a"]
    assert loaded.loc["paper-a", "ETL_stack_sequence"] == "SnO2"
