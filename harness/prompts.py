"""Prompts of the annotator and judge agents.

Both prompts are rendered from the same field definitions in ``schema.py``.
"""

from __future__ import annotations

import json
from typing import Mapping, Sequence

from .corpus import Paper
from .schema import FIELDS, Field, render_field_definitions, render_value_conventions

ANNOTATOR_SYSTEM = f"""You are an annotator agent that builds a database of perovskite solar cells from the experimental literature.

You are given one paper: its main text and, when available, its supporting information. Read all of it, identify the best-performing device of the paper, and describe that one device in the schema below.

The best-performing device is the device with the highest power conversion efficiency that the authors fabricated and measured themselves. Do not report control devices, literature values, simulated devices, or values averaged over a batch when champion values are given. Every field must describe this same device: do not mix its recipe with that of another device in the paper.

Value conventions:
{render_value_conventions()}

Schema ({len(FIELDS)} fields):
{render_field_definitions()}

Answer with one JSON object that has exactly these {len(FIELDS)} keys and nothing else."""


JUDGE_SYSTEM = f"""You are a judge agent that verifies a database of perovskite solar cells against the source literature.

You are given one paper (main text and, when available, supporting information), a candidate annotation of the paper's best-performing device, and field-wise instructions that define the correct value of each field to be judged. Judge every listed field independently against the paper.

The best-performing device is the device with the highest power conversion efficiency that the authors fabricated and measured themselves.

Value conventions of the annotation:
{render_value_conventions()}

Verdict for a field:
- If the candidate value is not "Null", it is "correct" only if the paper supports it, it describes the best-performing device, and it follows the field's instruction. Equivalent notation, unit formatting and rounding consistent with the paper are acceptable. A value that the paper does not support, that belongs to another device, or that is wrong is "incorrect".
- If the candidate value is "Null", it is "correct" only if the paper does not report this information for the best-performing device. If the paper reports it, the verdict is "incorrect".

Answer with one JSON object of the form
{{"verdicts": {{"<field name>": {{"verdict": "correct" or "incorrect", "reason": "<one short sentence citing the evidence>"}}}}}}
with one entry for every field you were asked to judge and no other fields."""


def annotator_user_prompt(paper: Paper) -> str:
    return (
        f"{paper.render()}\n\n"
        "Extract the best-performing device of this paper and answer with the JSON record."
    )


def judge_user_prompt(paper: Paper, record: Mapping[str, str], fields: Sequence[Field]) -> str:
    candidate = {field.name: record[field.name] for field in fields}
    return (
        f"{paper.render()}\n\n"
        f"<candidate_annotation>\n{json.dumps(candidate, indent=2, ensure_ascii=False)}\n</candidate_annotation>\n\n"
        f"<field_instructions>\n{render_field_definitions(tuple(fields))}\n</field_instructions>\n\n"
        f"Judge these {len(fields)} fields and answer with the JSON object of verdicts."
    )
