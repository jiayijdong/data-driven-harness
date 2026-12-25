"""Field-wise judge agents: verify a candidate record against its source paper."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from .corpus import Paper
from .llm import ChatModel, LLMOutputError
from .prompts import JUDGE_SYSTEM, judge_user_prompt
from .schema import FIELDS, Field

DEFAULT_JUDGE_MODELS = ("gpt-5-mini", "o3")

CORRECT = "correct"
INCORRECT = "incorrect"


def _parse_verdicts(answer: Mapping[str, Any], fields: Sequence[Field]) -> dict[str, dict[str, str]]:
    """Keep the well-formed verdicts for the requested fields."""
    raw = answer.get("verdicts", answer)
    parsed: dict[str, dict[str, str]] = {}
    if not isinstance(raw, Mapping):
        return parsed
    for field in fields:
        entry = raw.get(field.name)
        if isinstance(entry, Mapping):
            verdict, reason = entry.get("verdict"), entry.get("reason", "")
        else:
            verdict, reason = entry, ""
        verdict = str(verdict).strip().lower()
        if verdict in (CORRECT, INCORRECT):
            parsed[field.name] = {"verdict": verdict, "reason": str(reason)}
    return parsed


class Judge:
    """One judge agent.

    ``fields_per_call`` bounds how many fields are judged in one model call;
    by default the whole record is judged in a single call.
    """

    def __init__(self, model: ChatModel, fields_per_call: int | None = None, max_rounds: int = 2) -> None:
        self.model = model
        self.name = model.name
        self._fields_per_call = fields_per_call
        self._max_rounds = max_rounds

    def judge(self, paper: Paper, record: Mapping[str, str]) -> dict[str, dict[str, str]]:
        """Return ``{field name: {"verdict": "correct" | "incorrect", "reason": str}}`` for all fields."""
        verdicts: dict[str, dict[str, str]] = {}
        pending: list[Field] = list(FIELDS)
        for _ in range(self._max_rounds):
            size = self._fields_per_call or len(pending)
            for start in range(0, len(pending), size):
                batch = pending[start:start + size]
                answer = self.model.complete_json(JUDGE_SYSTEM, judge_user_prompt(paper, record, batch))
                verdicts.update(_parse_verdicts(answer, batch))
            # Fields the judge skipped or answered malformed are asked again.
            pending = [field for field in FIELDS if field.name not in verdicts]
            if not pending:
                break
        if pending:
            missing = ", ".join(field.name for field in pending[:5])
            raise LLMOutputError(f"judge {self.name} gave no verdict for {len(pending)} fields ({missing}, ...)")
        return {field.name: verdicts[field.name] for field in FIELDS}
