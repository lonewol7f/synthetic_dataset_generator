from dataclasses import dataclass
from typing import ClassVar, Protocol, TypeVar

from pydantic import BaseModel, ValidationError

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
    def __init__(self, backend: Backend) -> None:
        self._backend = backend

    @property
    def model(self) -> str:
        return self._backend.model

    def generate(self, prompt: str, schema: type[T]) -> T | InvalidOutput:
        json_schema = schema.model_json_schema()
        raw = self._backend.complete(prompt, json_schema)
        try:
            return schema.model_validate_json(raw)
        except ValidationError as first_error:
            retry_prompt = (
                f"{prompt}\n\nYour previous reply was invalid:\n{first_error}\n"
                "Reply again with JSON that matches the schema."
            )
        raw = self._backend.complete(retry_prompt, json_schema)
        try:
            return schema.model_validate_json(raw)
        except ValidationError as second_error:
            return InvalidOutput(raw_text=raw, error=str(second_error))
