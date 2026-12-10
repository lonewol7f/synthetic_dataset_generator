from collections.abc import Callable

import pytest

from groundset.models.client import Backend, BackendError
from tests.models.fake_server import ollama, openai, serve


@pytest.mark.parametrize("status", [301, 302, 303, 307, 308])
@pytest.mark.parametrize(
    ("backend", "path"), [(ollama, "/api/chat"), (openai, "/chat/completions")]
)
def test_a_redirect_is_refused_and_its_target_receives_nothing(
    monkeypatch: pytest.MonkeyPatch,
    backend: Callable[[str], Backend],
    path: str,
    status: int,
) -> None:
    monkeypatch.setenv("TEST_KEY", "secret")
    with serve({}) as target:
        elsewhere = f"http://127.0.0.1:{target.server_port}/elsewhere"
        with serve({}, redirect=(status, elsewhere)) as configured:
            host = f"http://127.0.0.1:{configured.server_port}"

            with pytest.raises(BackendError) as raised:
                backend(host).complete("private text", {})

    assert target.requests == []
    message = str(raised.value)
    assert f"{host}{path}" in message
    assert elsewhere in message
    assert "host" in message and "config" in message


def test_escape_codes_in_the_redirect_address_are_not_passed_on() -> None:
    with serve({}, redirect=(302, "http://a.example/\x1b[2Kspoof")) as configured:
        host = f"http://127.0.0.1:{configured.server_port}"

        with pytest.raises(BackendError) as raised:
            ollama(host).complete("text", {})

    assert "spoof" in str(raised.value)
    assert str(raised.value).isprintable()
