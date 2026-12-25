"""Scripted stand-ins for the language-model backbones, so the agents run without network access."""

from __future__ import annotations

import json
import re
from typing import Any, Callable

from harness.schema import FIELD_NAMES, NULL

CANDIDATE = re.compile(r"<candidate_annotation>\n(.*?)\n</candidate_annotation>", re.S)


def example_record() -> dict[str, str]:
    record = {name: NULL for name in FIELD_NAMES}
    record.update(
        {
            "Ref_DOI": "10.0000/example",
            "Ref_publication_year": "2021",
            "Cell_architecture": "NIP",
            "Cell_stack_sequence": "FTO/SnO2/Perovskite/Spiro-OMeTAD/Au",
            "ETL_stack_sequence": "SnO2",
            "HTL_stack_sequence": "Spiro-OMeTAD",
            "Perovskite_composition_long_form": "Cs0.05(FA0.83MA0.17)0.95Pb(I0.83Br0.17)3",
            "JV_measured_reverse_scan_PCE": "21.3 %",
        }
    )
    return record


class ScriptedModel:
    """Answers every call with ``reply(system, user)`` and records the prompts it saw."""

    def __init__(self, name: str, reply: Callable[[str, str], dict[str, Any]]) -> None:
        self.name = name
        self._reply = reply
        self.calls: list[tuple[str, str]] = []

    def complete_json(self, system: str, user: str) -> dict[str, Any]:
        self.calls.append((system, user))
        return self._reply(system, user)


def judged_fields(user_prompt: str) -> dict[str, str]:
    """The candidate values a judge prompt asks about."""
    return json.loads(CANDIDATE.search(user_prompt).group(1))
