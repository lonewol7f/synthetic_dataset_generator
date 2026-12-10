"""The embedding model is cached in the user's own cache folder, not the shared temp folder."""

from collections.abc import Iterable, Iterator
from pathlib import Path

import pytest

from groundset.models.client import ModelClient
from groundset.models.stub import StubBackend
from groundset.pipeline import stages
from tests.pipeline.conftest import make_config, reply


def cache_folder_used(tmp_path: Path, tea: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Run the dedup stage with the embedder class replaced; return the cache_dir it was given."""
    created: list[str | None] = []

    class FakeEmbedding:
        def __init__(self, model_name: str, cache_dir: str | None = None) -> None:
            created.append(cache_dir)

        def embed(self, texts: Iterable[str]) -> Iterator[list[float]]:
            return iter([[1.0, 0.0] for _ in texts])

    monkeypatch.setattr("groundset.pipeline.dedup.TextEmbedding", FakeEmbedding)
    # A model name of its own, because a loaded embedder is reused for the rest of the process.
    config = make_config(target_samples=1, overgenerate=1, embedding_model=str(tmp_path))
    run_dir = tmp_path / "run"
    stages.ingest(config, [tea], run_dir)
    stages.generate(config, ModelClient(StubBackend([reply("Q?", "A")])), run_dir)
    stages.dedup(config, run_dir)
    [cache_dir] = created
    return Path(str(cache_dir))


def test_the_model_is_cached_under_xdg_cache_home(
    tmp_path: Path, tea: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))

    assert cache_folder_used(tmp_path, tea, monkeypatch) == tmp_path / "xdg" / "groundset"


@pytest.mark.parametrize("value", [None, "", "relative/folder"])
def test_without_a_usable_xdg_cache_home_the_model_is_cached_in_the_home_folder(
    tmp_path: Path, tea: Path, monkeypatch: pytest.MonkeyPatch, value: str | None
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    if value is None:
        monkeypatch.delenv("XDG_CACHE_HOME", raising=False)
    else:
        monkeypatch.setenv("XDG_CACHE_HOME", value)

    folder = cache_folder_used(tmp_path, tea, monkeypatch)

    assert folder == tmp_path / "home" / ".cache" / "groundset"
