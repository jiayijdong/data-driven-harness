"""Annotator agent: one paper in, one schema-conformant device record out."""

from __future__ import annotations

from .corpus import Paper
from .llm import ChatModel
from .prompts import ANNOTATOR_SYSTEM, annotator_user_prompt
from .schema import normalize_record

DEFAULT_ANNOTATOR_MODEL = "gpt-5-mini"


class Annotator:
    """Reads the full paper and emits the record of its best-performing device."""

    def __init__(self, model: ChatModel) -> None:
        self.model = model

    def annotate(self, paper: Paper) -> dict[str, str]:
        raw = self.model.complete_json(ANNOTATOR_SYSTEM, annotator_user_prompt(paper))
        return normalize_record(raw)
