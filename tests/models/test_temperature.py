from pathlib import Path

import pytest
import yaml
from pydantic import BaseModel

from groundset.config import Config, load_config
from groundset.models.factory import build_client
from tests.models.fake_server import serve


class Qa(BaseModel):
    question: str
    answer: str


CONTENT = '{"question": "Q?", "answer": "A"}'


def sent_body(tmp_path: Path, role: str, provider: str = "ollama", **model: object) -> dict:  # type: ignore[type-arg]
    """The request body the generator or judge sends, for a config written to disk."""
    reply: dict[str, object] = {
        "message": {"content": CONTENT},
        "choices": [{"message": {"content": CONTENT}}],
    }
    with serve(reply) as server:
        host = f"http://127.0.0.1:{server.server_port}"
        entry: dict[str, object] = {"provider": provider, "model": "m", "host": host}
        config = {"generator": dict(entry), "judge": dict(entry)}
        config[role] |= model
        path = tmp_path / "config.yaml"
        path.write_text(yaml.safe_dump(config))
        build_client(getattr(load_config(path), role)).generate("Hi", Qa)
        body = server.requests[0]["body"]
    assert isinstance(body, dict)
    return body


def test_the_judge_runs_at_temperature_0_by_default(tmp_path: Path) -> None:
    assert sent_body(tmp_path, "judge")["options"]["temperature"] == 0


def test_at_temperature_0_the_reply_length_is_capped_so_a_looping_model_stops(
    tmp_path: Path,
) -> None:
    assert sent_body(tmp_path, "judge")["options"]["num_predict"] == 4096


def test_the_generator_keeps_the_model_default_temperature(tmp_path: Path) -> None:
    assert "options" not in sent_body(tmp_path, "generator")


def test_a_temperature_in_config_is_sent(tmp_path: Path) -> None:
    assert sent_body(tmp_path, "judge", temperature=0.3)["options"] == {"temperature": 0.3}


def test_an_explicit_null_keeps_the_judge_models_own_default(tmp_path: Path) -> None:
    assert "options" not in sent_body(tmp_path, "judge", temperature=None)


def test_an_openai_compatible_judge_also_runs_at_temperature_0(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")

    assert sent_body(tmp_path, "judge", provider="openai")["temperature"] == 0


def test_the_config_snapshot_keeps_the_judge_temperature(tmp_path: Path) -> None:
    config = Config.model_validate(
        {
            "generator": {"provider": "ollama", "model": "g"},
            "judge": {"provider": "ollama", "model": "j", "temperature": None},
        }
    )

    again = Config.model_validate(config.model_dump(mode="json"))

    assert again.judge.temperature is None
