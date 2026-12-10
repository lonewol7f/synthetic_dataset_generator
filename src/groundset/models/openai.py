import json
import os
import urllib.error
import urllib.request

from groundset.models.client import BackendError
from groundset.models.transport import open_url


class OpenAICompatBackend:
    """Any endpoint that speaks the OpenAI chat completions API with `json_schema` output."""

    def __init__(
        self,
        model: str,
        host: str,
        api_key_env: str,
        timeout: float = 300.0,
        temperature: float | None = None,
    ) -> None:
        self.model = model
        self._temperature = temperature
        self._url = f"{host.rstrip('/')}/chat/completions"
        self._api_key_env = api_key_env
        self._timeout = timeout

    def complete(self, prompt: str, json_schema: dict[str, object]) -> str:
        key = os.environ.get(self._api_key_env)
        if not key:
            raise BackendError(
                f"The environment variable {self._api_key_env} is not set. "
                f"Export your API key as {self._api_key_env} before running."
            )
        payload: dict[str, object] = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "reply", "schema": json_schema},
            },
        }
        if self._temperature is not None:
            payload["temperature"] = self._temperature
        request = urllib.request.Request(
            self._url,
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
        )
        try:
            with open_url(request, self._timeout) as response:
                body: object = json.load(response)
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as err:
            raise BackendError(
                f"Cannot get a reply from {self._url}: {err}. Check host in your config "
                f"and that the key in {self._api_key_env} is valid."
            ) from err
        return _content(body, self._url)


def _content(body: object, url: str) -> str:
    if isinstance(body, dict):
        choices = body.get("choices")
        if isinstance(choices, list) and choices and isinstance(choices[0], dict):
            message = choices[0].get("message")
            if isinstance(message, dict) and isinstance(message.get("content"), str):
                return str(message["content"])
    raise BackendError(
        f"Unexpected reply from {url}. Check that the host is an OpenAI-compatible endpoint."
    )
