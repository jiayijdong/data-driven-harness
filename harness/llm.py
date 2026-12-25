"""Language-model backbones for the agents.

The agents only need one operation: send a system prompt and a user prompt and
get one JSON object back. ``ChatModel`` is that interface; ``OpenAIChatModel``
implements it for the backbones used in the paper (``gpt-5-mini`` as annotator,
``gpt-5-mini`` and ``o3`` as judges).
"""

from __future__ import annotations

import json
from typing import Any, Protocol


class LLMOutputError(RuntimeError):
    """The model did not return a usable JSON object."""


class ChatModel(Protocol):
    name: str

    def complete_json(self, system: str, user: str) -> dict[str, Any]:
        """Return the model's answer to ``user`` under ``system`` as a JSON object."""
        ...


class OpenAIChatModel:
    """A chat model served through the OpenAI API.

    The API key is read from the ``OPENAI_API_KEY`` environment variable unless
    a configured ``client`` is passed in. No sampling parameters are set, so
    the same code serves reasoning and non-reasoning models.
    """

    def __init__(self, model: str, client: Any = None, max_attempts: int = 3) -> None:
        if client is None:
            from openai import OpenAI

            client = OpenAI()
        self.name = model
        self._client = client
        self._max_attempts = max_attempts

    def complete_json(self, system: str, user: str) -> dict[str, Any]:
        last_error: Exception | None = None
        for _ in range(self._max_attempts):
            response = self._client.chat.completions.create(
                model=self.name,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                response_format={"type": "json_object"},
            )
            text = response.choices[0].message.content or ""
            try:
                parsed = json.loads(text)
            except json.JSONDecodeError as error:
                last_error = error
                continue
            if isinstance(parsed, dict):
                return parsed
            last_error = LLMOutputError(f"expected a JSON object, got {type(parsed).__name__}")
        raise LLMOutputError(f"{self.name} returned no valid JSON object: {last_error}")
