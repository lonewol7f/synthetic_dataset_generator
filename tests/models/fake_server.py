import json
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, HTTPServer


class FakeServer(HTTPServer):
    """Records JSON POSTs and answers each with `response`."""

    requests: list[dict[str, object]]
    response: dict[str, object]


class _Handler(BaseHTTPRequestHandler):
    server: FakeServer

    def do_POST(self) -> None:
        body = self.rfile.read(int(self.headers["Content-Length"]))
        self.server.requests.append(
            {"path": self.path, "body": json.loads(body), "auth": self.headers.get("Authorization")}
        )
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(self.server.response).encode())

    def log_message(self, format: str, *args: object) -> None:
        pass


@contextmanager
def serve(response: dict[str, object]) -> Iterator[FakeServer]:
    server = FakeServer(("127.0.0.1", 0), _Handler)
    server.requests = []
    server.response = response
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()
