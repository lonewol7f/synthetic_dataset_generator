from dataclasses import dataclass
from typing import ClassVar, Protocol, TypeVar

from pydantic import BaseModel, ValidationError

from groundset.models.budget import CallBudget

T = TypeVar("T", bound=BaseModel)


class BackendError(Exception):
    """A backend could not produce a reply (unreachable server, malformed response)."""


class Backend(Protocol):
    """Text in, raw text out. Backends request schema-constrained output where they can."""

    model: str

    def complete(self, prompt: str, json_schema: dict[str, object]) -> str: ...


@dataclass(frozen=True)
class InvalidOutput:
    """A reply that failed validation twice. Keeps the raw text of the last reply."""

    reason: ClassVar[str] = "invalid_output"
    raw_text: str
    error: str


class ModelClient:
    def __init__(self, backend: Backend, budget: CallBudget | None = None) -> None:
        self._backend = backend
        self._budget = budget

    def with_budget(self, budget: CallBudget) -> "ModelClient":
        """The same backend, counting every call (retries included) against a shared budget."""
        return ModelClient(self._backend, budget)

    def _complete(self, prompt: str, json_schema: dict[str, object]) -> str:
        if self._budget is not None:
            self._budget.spend()
        return self._backend.complete(prompt, json_schema)

    @property
    def model(self) -> str:
        return self._backend.model

    def generate(self, prompt: str, schema: type[T]) -> T | InvalidOutput:
        json_schema = schema.model_json_schema()
        raw = self._complete(prompt, json_schema)
        try:
            return schema.model_validate_json(raw)
        except ValidationError as first_error:
            retry_prompt = (
                f"{prompt}\n\nYour previous reply was invalid:\n{first_error}\n"
                "Reply again with JSON that matches the schema."
            )
        raw = self._complete(retry_prompt, json_schema)
        try:
            return schema.model_validate_json(raw)
        except ValidationError as second_error:
            return InvalidOutput(raw_text=raw, error=str(second_error))
