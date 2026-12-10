import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from pydantic import BaseModel

from groundset.config import ModelConfig
from groundset.models.client import BackendError, ModelClient
from groundset.models.factory import build_client
from groundset.models.ollama import OllamaBackend
from tests.models.fake_server import serve


class Qa(BaseModel):
    question: str
    answer: str


class FakeOllama(HTTPServer):
    requests: list[dict[str, object]]
    reply: str


class Handler(BaseHTTPRequestHandler):
    server: FakeOllama

    def do_POST(self) -> None:
        body = self.rfile.read(int(self.headers["Content-Length"]))
        self.server.requests.append({"path": self.path, "body": json.loads(body)})
        payload = json.dumps({"message": {"role": "assistant", "content": self.server.reply}})
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(payload.encode())

    def log_message(self, format: str, *args: object) -> None:
        pass


@pytest.fixture
def fake_ollama() -> Iterator[FakeOllama]:
    server = FakeOllama(("127.0.0.1", 0), Handler)
    server.requests = []
    server.reply = '{"question": "What is X?", "answer": "Y"}'
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server
    server.shutdown()
    server.server_close()


def test_ollama_backend_requests_schema_constrained_output(fake_ollama: FakeOllama) -> None:
    host = f"http://127.0.0.1:{fake_ollama.server_port}"
    client = ModelClient(OllamaBackend(model="llama3.1:8b", host=host))

    result = client.generate("Write a question.", Qa)

    assert result == Qa(question="What is X?", answer="Y")
    request = fake_ollama.requests[0]
    assert request["path"] == "/api/chat"
    body = request["body"]
    assert isinstance(body, dict)
    assert body["model"] == "llama3.1:8b"
    assert body["format"] == Qa.model_json_schema()
    assert body["stream"] is False


def test_ollama_backend_unreachable_raises_a_clear_error() -> None:
    client = ModelClient(OllamaBackend(model="m", host="http://127.0.0.1:1"))

    with pytest.raises(BackendError, match="ollama serve"):
        client.generate("hi", Qa)


def test_think_false_in_config_turns_off_thinking(fake_ollama: FakeOllama) -> None:
    host = f"http://127.0.0.1:{fake_ollama.server_port}"
    config = ModelConfig(provider="ollama", model="qwen3:4b", host=host, think=False)

    build_client(config).generate("Write a question.", Qa)

    body = fake_ollama.requests[0]["body"]
    assert isinstance(body, dict)
    assert body["think"] is False


def test_without_think_in_config_the_model_default_is_kept(fake_ollama: FakeOllama) -> None:
    host = f"http://127.0.0.1:{fake_ollama.server_port}"
    config = ModelConfig(provider="ollama", model="qwen3:4b", host=host)

    build_client(config).generate("Write a question.", Qa)

    body = fake_ollama.requests[0]["body"]
    assert isinstance(body, dict)
    assert "think" not in body


def test_an_unexpected_reply_is_shown_truncated_and_without_control_characters() -> None:
    with serve({"error": "\x1b[2K\rspoof " + "x" * 5000}) as server:
        backend = OllamaBackend(model="m", host=f"http://127.0.0.1:{server.server_port}")

        with pytest.raises(BackendError) as raised:
            backend.complete("hi", {})

    message = str(raised.value)
    assert "spoof" in message
    assert message.isprintable()
    assert len(message) < 500
