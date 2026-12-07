import json
import urllib.error
import urllib.request

from groundset.models.client import BackendError


class OllamaBackend:
    def __init__(
        self, model: str, host: str, timeout: float = 300.0, think: bool | None = None
    ) -> None:
        self.model = model
        self._think = think
        self._url = f"{host.rstrip('/')}/api/chat"
        self._timeout = timeout

    def complete(self, prompt: str, json_schema: dict[str, object]) -> str:
        payload: dict[str, object] = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "format": json_schema,
            "stream": False,
        }
        if self._think is not None:
            payload["think"] = self._think
        request = urllib.request.Request(
            self._url,
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=self._timeout) as response:
                body: object = json.load(response)
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as err:
            raise BackendError(
                f"Cannot reach Ollama at {self._url}. Start it with `ollama serve`, "
                f"and pull the model with `ollama pull {self.model}`."
            ) from err
        if not isinstance(body, dict) or not isinstance(body.get("message"), dict):
            raise BackendError(
                f"Unexpected reply from Ollama at {self._url}: {body!r}. "
                "Check that the host is an Ollama server and that it is up to date."
            )
        content: object = body["message"].get("content")
        if not isinstance(content, str):
            raise BackendError(
                f"Ollama reply at {self._url} has no message content. "
                f"Check that `{self.model}` is a chat model: `ollama show {self.model}`."
            )
        return content
