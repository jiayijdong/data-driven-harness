"""Device schema shared by the annotator and the judge agents.

The schema has 97 fields in seven categories. Every field has a fixed name, a
value convention and explicit null semantics: a field the paper does not
support is the literal string ``"Null"``, never an omitted key.

The annotator prompt and the judge rubric are both rendered from ``FIELDS``, so
extraction and verification share one specification.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

NULL = "Null"

REFERENCE = "Reference Data"
CELL = "Cell Definition"
STACK = "Device Stack"
SYNTHESIS = "Material Synthesis"
FABRICATION = "Device Fabrication"
JV = "J-V Metrics"
STABILITY = "Stability Metrics"

CATEGORIES = (REFERENCE, CELL, STACK, SYNTHESIS, FABRICATION, JV, STABILITY)

VALUE_CONVENTIONS = (
    "Every value is a string.",
    'A field with no support in the paper is the literal string "Null". Never omit a key and never guess.',
    'Numbers keep their unit, separated by a space: "0.7 cm2", "773 C", "40 min", "17.01 %".',
    'Layer stacks are ordered from the substrate to the top contact and joined by "/": "TiO2/ZrO2/carbon".',
    'A per-layer property of a multi-layer stack lists one entry per layer in stack order, joined by "/": '
    '"2500 nm/10000 nm". Use "Null" for a layer whose entry is not reported.',
    'Several entries of the same kind (compounds, concentrations) are joined by ";" in a consistent order: '
    '"MAI;PbI2;F-FAI".',
    'Boolean fields are "True" or "False".',
)


@dataclass(frozen=True)
class Field:
    name: str
    category: str
    definition: str


def _transport_layer(prefix: str, layer: str) -> list[Field]:
    """The 14 fields shared by the electron- and hole-transport layers."""
    return [
        Field(f"{prefix}_thickness", STACK,
              f"Thickness of the {layer}, with unit; one entry per layer of the stack."),
        Field(f"{prefix}_stack_sequence", STACK,
              f"Materials of the {layer}, ordered from the substrate side to the top-contact side."),
        Field(f"{prefix}_additive_compound", SYNTHESIS,
              f"Additive or dopant compounds added to the {layer} or its precursor."),
        Field(f"{prefix}_additive_concentration", SYNTHESIS,
              f"Concentration or amount of each {layer} additive, with unit, in the order of the compounds."),
        Field(f"{prefix}_deposition_method", FABRICATION,
              f"Deposition method of the {layer}; one entry per layer of the stack."),
        Field(f"{prefix}_deposition_solution_concentration", SYNTHESIS,
              f"Concentration of the solution or dispersion used to deposit the {layer}, with unit."),
        Field(f"{prefix}_deposition_solvents_compound", SYNTHESIS,
              f"Solvents of the solution used to deposit the {layer}."),
        Field(f"{prefix}_deposition_synthesis_atmosphere", FABRICATION,
              f"Atmosphere in which the {layer} is deposited (for example Air, Nitrogen)."),
        Field(f"{prefix}_deposition_synthesis_atmosphere_pressure", FABRICATION,
              f"Pressure of the atmosphere during deposition of the {layer}, with unit."),
        Field(f"{prefix}_deposition_synthesis_atmosphere_relative_humidity", FABRICATION,
              f"Relative humidity during deposition of the {layer}, with unit."),
        Field(f"{prefix}_deposition_spin_coating_speed", FABRICATION,
              f"Spin-coating speed used for the {layer}, with unit."),
        Field(f"{prefix}_deposition_spin_coating_time", FABRICATION,
              f"Spin-coating duration used for the {layer}, with unit."),
        Field(f"{prefix}_deposition_thermal_annealing_temperature", FABRICATION,
              f"Thermal annealing temperature of the {layer}, with unit."),
        Field(f"{prefix}_deposition_thermal_annealing_time", FABRICATION,
              f"Thermal annealing duration of the {layer}, with unit."),
    ]


FIELDS: tuple[Field, ...] = (
    # Reference data
    Field("Ref_DOI", REFERENCE, "DOI of the paper."),
    Field("Ref_journal", REFERENCE, "Journal in which the paper is published."),
    Field("Ref_publication_year", REFERENCE, "Year of publication, four digits."),
    Field("Ref_title", REFERENCE, "Title of the paper."),
    # Cell definition
    Field("Cell_architecture", CELL,
          'Device polarity: "NIP" for n-i-p (regular) devices, "PIN" for p-i-n (inverted) devices.'),
    Field("Cell_stack_sequence", CELL,
          "Complete layer stack of the device, from the substrate to the top contact."),
    Field("Cell_area_measured", CELL,
          "Active (or aperture) area of the device used for the J-V measurement, with unit."),
    # Electron-transport layer
    *_transport_layer("ETL", "electron-transport layer"),
    # Perovskite absorber
    Field("Perovskite_dimension", STACK,
          'Dimensionality of the perovskite absorber, for example "3D", "2D", "2D/3D".'),
    Field("Perovskite_thickness", STACK, "Thickness of the perovskite absorber, with unit."),
    Field("Perovskite_composition_long_form", STACK,
          "Full chemical formula of the perovskite absorber with stoichiometric coefficients, "
          'for example "Cs0.05(FA0.83MA0.17)0.95Pb(I0.83Br0.17)3".'),
    Field("Perovskite_additive_compound", SYNTHESIS,
          "Additive compounds introduced into the perovskite precursor or film; "
          "exclude the precursors that define the stoichiometric composition."),
    Field("Perovskite_additive_concentration", SYNTHESIS,
          "Concentration or amount of each perovskite additive, with unit or reference basis, "
          "in the order of the compounds."),
    Field("Perovskite_bandgap", STACK, "Optical bandgap of the perovskite absorber, with unit."),
    Field("Perovskite_deposition_method", FABRICATION, "Deposition method of the perovskite absorber."),
    Field("Perovskite_deposition_sequential_spin_coating", FABRICATION,
          '"True" if the perovskite is formed by sequential (two-step) deposition, '
          '"False" if it is formed in one step.'),
    Field("Perovskite_deposition_spin_coating_antisolvent", FABRICATION,
          "Antisolvent applied during spin coating of the perovskite."),
    Field("Perovskite_deposition_reaction_solutions_compounds", SYNTHESIS,
          "Precursor compounds dissolved in the perovskite reaction solution(s)."),
    Field("Perovskite_deposition_reaction_solutions_concentrations", SYNTHESIS,
          "Concentration of each precursor compound, with unit, in the order of the compounds."),
    Field("Perovskite_deposition_final_solutions_concentration_before_deposition", SYNTHESIS,
          "Overall concentration of the final perovskite precursor solution before deposition, with unit."),
    Field("Perovskite_deposition_solvents_compound", SYNTHESIS,
          "Solvents of the perovskite precursor solution."),
    Field("Perovskite_deposition_solvents_mixing_ratio", SYNTHESIS,
          "Mixing ratio of the precursor solvents, in the order of the solvents, with its basis (v/v, w/w)."),
    Field("Perovskite_deposition_synthesis_atmosphere", FABRICATION,
          "Atmosphere in which the perovskite is deposited."),
    Field("Perovskite_deposition_synthesis_atmosphere_pressure", FABRICATION,
          "Pressure of the atmosphere during perovskite deposition, with unit."),
    Field("Perovskite_deposition_synthesis_atmosphere_relative_humidity", FABRICATION,
          "Relative humidity during perovskite deposition, with unit."),
    Field("Perovskite_deposition_spin_coating_speed", FABRICATION,
          "Spin-coating speed used for the perovskite, with unit; list each step in order."),
    Field("Perovskite_deposition_spin_coating_time", FABRICATION,
          "Spin-coating duration used for the perovskite, with unit; list each step in order."),
    Field("Perovskite_deposition_thermal_annealing_atmosphere", FABRICATION,
          "Atmosphere in which the perovskite film is thermally annealed."),
    Field("Perovskite_deposition_thermal_annealing_temperature", FABRICATION,
          "Thermal annealing temperature of the perovskite film, with unit."),
    Field("Perovskite_deposition_thermal_annealing_time", FABRICATION,
          "Thermal annealing duration of the perovskite film, with unit."),
    Field("Perovskite_surface_treatment_material", STACK,
          "Material applied to the perovskite surface as a post-deposition treatment or passivation layer."),
    Field("Perovskite_surface_treatment_method", FABRICATION,
          "Method used to apply the perovskite surface treatment."),
    Field("Perovskite_surface_treatment_solution_concentration", SYNTHESIS,
          "Concentration of the surface-treatment solution, with unit."),
    Field("Perovskite_surface_treatment_solvents_compound", SYNTHESIS,
          "Solvents of the surface-treatment solution."),
    Field("Perovskite_surface_treatment_synthesis_atmosphere", FABRICATION,
          "Atmosphere in which the surface treatment is applied."),
    Field("Perovskite_surface_treatment_synthesis_atmosphere_pressure", FABRICATION,
          "Pressure of the atmosphere during the surface treatment, with unit."),
    Field("Perovskite_surface_treatment_synthesis_atmosphere_relative_humidity", FABRICATION,
          "Relative humidity during the surface treatment, with unit."),
    Field("Perovskite_surface_treatment_deposition_spin_coating_speed", FABRICATION,
          "Spin-coating speed used for the surface treatment, with unit."),
    Field("Perovskite_surface_treatment_deposition_spin_coating_time", FABRICATION,
          "Spin-coating duration used for the surface treatment, with unit."),
    Field("Perovskite_surface_treatment_deposition_thermal_annealing_temperature", FABRICATION,
          "Thermal annealing temperature after the surface treatment, with unit."),
    Field("Perovskite_surface_treatment_deposition_thermal_annealing_time", FABRICATION,
          "Thermal annealing duration after the surface treatment, with unit."),
    # Hole-transport layer
    *_transport_layer("HTL", "hole-transport layer"),
    # Back contact and encapsulation
    Field("Backcontact_thickness", STACK, "Thickness of the back contact (top electrode), with unit."),
    Field("Backcontact_deposition_method", FABRICATION, "Deposition method of the back contact (top electrode)."),
    Field("Backcontact_deposition_atmosphere_pressure", FABRICATION,
          "Pressure during deposition of the back contact, with unit."),
    Field("Encapsulation_method", FABRICATION, "Encapsulation method and materials of the device."),
    Field("Encapsulation_atmosphere", FABRICATION, "Atmosphere in which the device is encapsulated."),
    # J-V metrics
    Field("JV_measured_device_matching", JV,
          '"True" if the reported J-V metrics belong to the same best-performing device that the '
          'stack and fabrication fields describe, "False" otherwise.'),
    Field("JV_measured_reverse_scan_Voc", JV, "Open-circuit voltage from the reverse J-V scan, with unit."),
    Field("JV_measured_reverse_scan_Jsc", JV, "Short-circuit current density from the reverse J-V scan, with unit."),
    Field("JV_measured_reverse_scan_FF", JV, "Fill factor from the reverse J-V scan, with unit."),
    Field("JV_measured_reverse_scan_PCE", JV,
          "Power conversion efficiency from the reverse J-V scan, with unit. If the scan direction is "
          "not stated, report the champion J-V metrics in the reverse-scan fields."),
    Field("JV_measured_forward_scan_Voc", JV, "Open-circuit voltage from the forward J-V scan, with unit."),
    Field("JV_measured_forward_scan_Jsc", JV, "Short-circuit current density from the forward J-V scan, with unit."),
    Field("JV_measured_forward_scan_FF", JV, "Fill factor from the forward J-V scan, with unit."),
    Field("JV_measured_forward_scan_PCE", JV, "Power conversion efficiency from the forward J-V scan, with unit."),
    Field("JV_measured_light_spectra", JV, 'Illumination spectrum of the J-V measurement, for example "AM1.5G".'),
    Field("JV_measured_light_spectra_intensity", JV, "Illumination intensity of the J-V measurement, with unit."),
    Field("JV_measured_scan_speed", JV, "Voltage scan speed of the J-V measurement, with unit."),
    Field("JV_measured_scan_delay_time", JV, "Delay (dwell) time per voltage step of the J-V measurement, with unit."),
    Field("JV_certified_PCE", JV,
          "Power conversion efficiency certified by an accredited independent laboratory, with unit."),
    Field("Stabilized_measured_PCE", JV,
          "Stabilized or steady-state power output efficiency measured by the authors, with unit."),
    Field("Stabilized_certified_PCE", JV,
          "Stabilized efficiency certified by an accredited independent laboratory, with unit."),
    # Stability metrics
    Field("Stability_test_device_matching", STABILITY,
          '"True" if the stability test was run on the same best-performing device configuration, '
          '"False" otherwise.'),
    Field("Stability_test_temperature", STABILITY, "Temperature of the stability test, with unit."),
    Field("Stability_test_atmosphere", STABILITY, "Atmosphere of the stability test."),
    Field("Stability_test_light_spectra", STABILITY, "Illumination spectrum of the stability test."),
    Field("Stability_test_light_intensity", STABILITY, "Illumination intensity of the stability test, with unit."),
    Field("Stability_test_relative_humidity", STABILITY, "Relative humidity of the stability test, with unit."),
    Field("Stability_PCE_after_time", STABILITY, "Duration of the stability test, with unit."),
    Field("Stability_PCE_after_time_value", STABILITY,
          "Efficiency at the end of the stability test, with unit: an absolute PCE or the retained "
          "fraction of the initial PCE, as reported."),
)

FIELD_NAMES: tuple[str, ...] = tuple(field.name for field in FIELDS)
FIELD_BY_NAME: dict[str, Field] = {field.name: field for field in FIELDS}
FIELDS_BY_CATEGORY: dict[str, tuple[Field, ...]] = {
    category: tuple(field for field in FIELDS if field.category == category) for category in CATEGORIES
}

assert len(FIELDS) == 97 and len(FIELD_BY_NAME) == 97

_NULL_SPELLINGS = {"", "null", "none", "nan", "n/a", "na", "not reported", "not available"}


def is_null(value: Any) -> bool:
    """True if ``value`` stands for "not reported"."""
    if value is None:
        return True
    if isinstance(value, float) and value != value:
        return True
    return str(value).strip().lower() in _NULL_SPELLINGS


def _to_text(value: Any) -> str:
    if is_null(value):
        return NULL
    if isinstance(value, bool):
        return "True" if value else "False"
    if isinstance(value, (list, tuple)):
        parts = [_to_text(item) for item in value]
        return ";".join(parts) if parts else NULL
    return str(value).strip()


def normalize_record(raw: Mapping[str, Any]) -> dict[str, str]:
    """Coerce a raw mapping into a complete record.

    The result has exactly the 97 schema keys in schema order, every value is a
    string, and a missing or empty value becomes ``"Null"``. Keys outside the
    schema are dropped.
    """
    return {name: _to_text(raw.get(name)) for name in FIELD_NAMES}


def render_field_definitions(fields: tuple[Field, ...] = FIELDS) -> str:
    """Field definitions as text, grouped by category, for prompts."""
    lines: list[str] = []
    for category in CATEGORIES:
        members = [field for field in fields if field.category == category]
        if not members:
            continue
        lines.append(f"[{category}]")
        lines.extend(f"- {field.name}: {field.definition}" for field in members)
        lines.append("")
    return "\n".join(lines).rstrip()


def render_value_conventions() -> str:
    return "\n".join(f"- {rule}" for rule in VALUE_CONVENTIONS)
