from pydantic import BaseModel

from groundset.models.client import InvalidOutput, ModelClient
from groundset.models.stub import StubBackend


class Qa(BaseModel):
    question: str
    answer: str


def test_valid_reply_parses_into_requested_model() -> None:
    client = ModelClient(StubBackend(['{"question": "What is X?", "answer": "Y"}']))

    result = client.generate("Write a question.", Qa)

    assert result == Qa(question="What is X?", answer="Y")


def test_invalid_reply_is_retried_once_with_the_validation_error_in_the_prompt() -> None:
    backend = StubBackend(
        ['{"question": "What is X?"}', '{"question": "What is X?", "answer": "Y"}']
    )

    result = ModelClient(backend).generate("Write a question.", Qa)

    assert result == Qa(question="What is X?", answer="Y")
    assert len(backend.prompts) == 2
    assert backend.prompts[1].startswith("Write a question.")
    assert "answer" in backend.prompts[1]


def test_second_invalid_reply_returns_invalid_output_with_the_raw_text() -> None:
    backend = StubBackend(['{"question": "What is X?"}', "not json at all"])

    result = ModelClient(backend).generate("Write a question.", Qa)

    assert isinstance(result, InvalidOutput)
    assert result.raw_text == "not json at all"
    assert result.error
    assert result.reason == "invalid_output"
    assert len(backend.prompts) == 2
