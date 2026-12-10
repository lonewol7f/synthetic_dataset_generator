import urllib.request
from collections.abc import Callable

import pytest

from groundset.models.client import Backend
from tests.models.fake_server import ollama, openai, serve

OLLAMA_REPLY: dict[str, object] = {"message": {"content": "from the model"}}
OPENAI_REPLY: dict[str, object] = {"choices": [{"message": {"content": "from the model"}}]}


def use_proxy(monkeypatch: pytest.MonkeyPatch, port: int) -> None:
    for name in ("no_proxy", "NO_PROXY"):
        monkeypatch.delenv(name, raising=False)
    for name in ("http_proxy", "HTTP_PROXY"):
        monkeypatch.setenv(name, f"http://127.0.0.1:{port}")
    # urllib keeps the first opener it builds, with the proxies it saw then.
    monkeypatch.setattr(urllib.request, "_opener", None)


@pytest.mark.parametrize(("backend", "reply"), [(ollama, OLLAMA_REPLY), (openai, OPENAI_REPLY)])
def test_text_for_a_model_on_this_computer_never_goes_through_a_proxy(
    monkeypatch: pytest.MonkeyPatch,
    backend: Callable[[str], Backend],
    reply: dict[str, object],
) -> None:
    monkeypatch.setenv("TEST_KEY", "secret")
    with serve(reply) as model, serve(reply) as proxy:
        use_proxy(monkeypatch, proxy.server_port)

        backend(f"http://127.0.0.1:{model.server_port}").complete("private text", {})

    assert proxy.requests == []
    assert len(model.requests) == 1


def test_a_model_on_another_computer_is_still_reached_through_the_proxy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with serve(OLLAMA_REPLY) as proxy:
        use_proxy(monkeypatch, proxy.server_port)

        ollama("http://model.example.invalid").complete("text", {})

    assert proxy.requests[0]["path"] == "http://model.example.invalid/api/chat"
