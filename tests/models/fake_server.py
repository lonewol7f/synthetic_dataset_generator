import json
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, HTTPServer

from groundset.models.client import Backend
from groundset.models.ollama import OllamaBackend
from groundset.models.openai import OpenAICompatBackend


class FakeServer(HTTPServer):
    """Records requests and answers each POST with `response`, or with a redirect."""

    requests: list[dict[str, object]]
    response: dict[str, object]
    redirect: tuple[int, str] | None  # (status, Location)


class _Handler(BaseHTTPRequestHandler):
    server: FakeServer

    def do_POST(self) -> None:
        body = self.rfile.read(int(self.headers["Content-Length"]))
        self.server.requests.append(
            {"path": self.path, "body": json.loads(body), "auth": self.headers.get("Authorization")}
        )
        if self.server.redirect:
            status, location = self.server.redirect
            self.send_response(status)
            self.send_header("Location", location)
            self.end_headers()
            return
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(self.server.response).encode())

    def do_GET(self) -> None:
        # A followed 301, 302 or 303 arrives as a GET.
        self.server.requests.append({"path": self.path, "auth": self.headers.get("Authorization")})
        self.send_response(200)
        self.end_headers()

    def log_message(self, format: str, *args: object) -> None:
        pass


@contextmanager
def serve(
    response: dict[str, object], redirect: tuple[int, str] | None = None
) -> Iterator[FakeServer]:
    server = FakeServer(("127.0.0.1", 0), _Handler)
    server.requests = []
    server.response = response
    server.redirect = redirect
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()


def ollama(host: str) -> Backend:
    return OllamaBackend(model="m", host=host)


def openai(host: str) -> Backend:
    """Reads its key from TEST_KEY."""
    return OpenAICompatBackend(model="m", host=host, api_key_env="TEST_KEY")
