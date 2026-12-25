from harness.schema import (
    CATEGORIES,
    FIELD_NAMES,
    FIELDS,
    FIELDS_BY_CATEGORY,
    NULL,
    is_null,
    normalize_record,
    render_field_definitions,
)


def test_schema_has_97_fields_in_seven_categories():
    assert len(FIELDS) == 97
    assert len(set(FIELD_NAMES)) == 97
    assert len(CATEGORIES) == 7
    assert sum(len(fields) for fields in FIELDS_BY_CATEGORY.values()) == 97
    assert all(FIELDS_BY_CATEGORY[category] for category in CATEGORIES)


def test_every_field_is_defined_in_the_shared_specification():
    rendered = render_field_definitions()
    for field in FIELDS:
        assert field.definition
        assert f"- {field.name}: " in rendered


def test_normalize_record_fills_every_field_with_a_string():
    record = normalize_record(
        {
            "Ref_DOI": "10.0000/example",
            "Cell_area_measured": 0.7,
            "JV_measured_device_matching": True,
            "ETL_thickness": None,
            "HTL_thickness": "  ",
            "Perovskite_deposition_reaction_solutions_compounds": ["MAI", "PbI2"],
            "not_a_schema_field": "dropped",
        }
    )
    assert list(record) == list(FIELD_NAMES)
    assert all(isinstance(value, str) for value in record.values())
    assert record["Cell_area_measured"] == "0.7"
    assert record["JV_measured_device_matching"] == "True"
    assert record["ETL_thickness"] == NULL and record["HTL_thickness"] == NULL
    assert record["Perovskite_bandgap"] == NULL
    assert record["Perovskite_deposition_reaction_solutions_compounds"] == "MAI;PbI2"


def test_null_spellings():
    assert all(is_null(value) for value in (None, "", "Null", "null", " NULL ", "N/A", float("nan")))
    assert not any(is_null(value) for value in ("0", "False", "3D", "Null/30 nm"))
