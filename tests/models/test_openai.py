import pytest
from pydantic import BaseModel

from groundset.models.client import BackendError, ModelClient
from groundset.models.openai import OpenAICompatBackend
from tests.models.fake_server import serve


class Qa(BaseModel):
    question: str
    answer: str


REPLY: dict[str, object] = {
    "choices": [{"message": {"role": "assistant", "content": '{"question": "Q?", "answer": "A"}'}}]
}


def test_the_backend_requests_a_json_schema_and_sends_the_key_from_the_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TEST_KEY", "sk-test")
    with serve(REPLY) as server:
        backend = OpenAICompatBackend(
            model="small-model",
            host=f"http://127.0.0.1:{server.server_port}/v1",
            api_key_env="TEST_KEY",
        )

        result = ModelClient(backend).generate("Write a question.", Qa)

    assert result == Qa(question="Q?", answer="A")
    request = server.requests[0]
    assert request["path"] == "/v1/chat/completions"
    assert request["auth"] == "Bearer sk-test"
    body = request["body"]
    assert isinstance(body, dict)
    assert body["model"] == "small-model"
    assert body["response_format"]["type"] == "json_schema"
    assert body["response_format"]["json_schema"]["schema"] == Qa.model_json_schema()


def test_a_missing_key_says_which_environment_variable_to_set(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("TEST_KEY", raising=False)
    backend = OpenAICompatBackend(model="m", host="http://127.0.0.1:1/v1", api_key_env="TEST_KEY")

    with pytest.raises(BackendError, match="TEST_KEY"):
        ModelClient(backend).generate("hi", Qa)
