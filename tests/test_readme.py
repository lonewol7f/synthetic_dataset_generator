import json
import re
from pathlib import Path

import click
import pytest
from typer.testing import CliRunner

from groundset.cli import app
from groundset.pipeline.store import read_jsonl, write_jsonl
from groundset.scoring.records import AnswerVerdict
from tests.models.fake_server import serve
from tests.scoring.conftest import sample, verdict

README = Path(__file__).parent.parent / "README.md"


def readme_commands() -> list[list[str]]:
    """Every `groundset ...` line in the README's bash blocks, split into words."""
    blocks = re.findall(r"```bash\n(.*?)```", README.read_text(), flags=re.DOTALL)
    lines = [line.strip() for block in blocks for line in block.splitlines()]
    return [line.split() for line in lines if line.startswith("groundset ")]


def test_the_readme_shows_groundset_commands() -> None:
    assert readme_commands()


def test_every_command_and_flag_in_the_readme_exists_in_the_cli() -> None:
    runner = CliRunner()
    for words in readme_commands():
        command = words[1]
        result = runner.invoke(app, [command, "--help"])
        assert result.exit_code == 0, f"README uses a command that does not exist: {command}"
        # CI forces colour, and the colour codes land in the middle of flag names.
        help_text = click.unstyle(result.output)
        for flag in (w for w in words if w.startswith("--")):
            assert flag in help_text, f"README uses {flag}, which `groundset {command}` lacks"


def test_the_readme_installs_the_locked_dependency_versions() -> None:
    text = README.read_text()

    assert "uv sync --frozen" in text
    # These resolve the newest versions instead of the ones in uv.lock.
    assert "pip install" not in text
    assert "uvx --from" not in text


def section(heading: str) -> str:
    """The README text under `## heading`, lowercased with whitespace collapsed."""
    pattern = rf"^## {re.escape(heading)}\n(.*?)(?=^## |\Z)"
    match = re.search(pattern, README.read_text(), re.MULTILINE | re.DOTALL)
    assert match, f"the README has no section {heading}"
    return " ".join(match.group(1).lower().split())


def test_the_readme_shows_the_score_command_with_the_quick_start_config() -> None:
    commands = [words for words in readme_commands() if words[1] == "score"]

    assert commands
    assert all("examples/groundset.yaml" in words for words in commands)


def test_the_answers_file_the_readme_example_writes_is_accepted_by_score(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    [example] = re.findall(r"```python\n(.*?)```", README.read_text(), flags=re.DOTALL)
    [command] = [words for words in readme_commands() if words[1] == "score"]
    odd = sample(1).model_copy(update={"question": f"One{chr(0x2028)}two{chr(0x85)}three?"})
    benchmark = tmp_path / "runs" / "RUN" / "export" / "benchmark.jsonl"
    write_jsonl(benchmark, [odd, sample(2)])
    assert chr(0x2028) in benchmark.read_text(), "an export holds it raw"
    monkeypatch.chdir(tmp_path)

    chunks = {s.question: s.chunk_text for s in (odd, sample(2))}
    exec(example, {"my_pipeline": lambda question: ("An answer.", [chunks[question]])})
    with serve({"message": {"content": verdict(True)}}) as server:
        config = tmp_path / "examples" / "groundset.yaml"
        config.parent.mkdir()
        host = f"http://127.0.0.1:{server.server_port}"
        config.write_text(
            "generator: {provider: ollama, model: g}\n"
            f"judge: {{provider: ollama, model: j, host: '{host}'}}\n"
        )
        result = CliRunner().invoke(app, command[1:])

    assert result.exit_code == 0, result.output
    assert "Source text retrieved: 2/2" in result.output
    saved = read_jsonl(tmp_path / "answers.score" / "verdicts.jsonl", AnswerVerdict)
    assert [(v.id, v.verdict) for v in saved] == [("s1", "correct"), ("s2", "correct")]
    first = (tmp_path / "answers.jsonl").read_text().split("\n")[0]
    assert json.loads(first)["question"] == odd.question


def test_the_score_section_describes_contents_and_not_dates_and_that_max_calls_continues() -> None:
    text = section("Score your pipeline")

    assert "newer benchmark" not in text
    assert "same contents" in text
    assert "judge settings" in text
    assert "raising `max_calls`" in text
    assert "continues a score" in text
    assert "`--force`" in text


def test_the_quick_start_describes_skipped_stages_by_contents_and_force_by_changed_output() -> None:
    text = section("Quick start")

    assert "same contents" in text
    assert "`ingest` is skipped once the chunks exist" in text
    assert "newer" not in text
    assert "changed review decisions" in text
    assert "again only if its output changed" in text
    assert "`--force` on `run` does every stage again" in text
    assert "--run-dir runs/run` resumes a run" in text


def test_the_quick_start_says_a_changed_config_needs_force_with_config_on_run() -> None:
    text = " ".join(section("Quick start").split())

    assert "a changed config needs a new run or `--force` on `run` together with `--config`" in text
    assert "without `--force` a resumed run keeps the settings saved in its directory" in text
    assert "or config needs" not in text


def test_the_score_section_says_scores_are_opinions_and_how_to_check_them() -> None:
    text = section("Score your pipeline")

    assert "judge's opinion" in text
    assert "20 verdicts" in text
    assert "verdicts.jsonl" in text
    assert "not proof" in text
    assert "can be left out" in text
    assert "needs a `generator`" in text
    assert "`id` in `benchmark.jsonl`" in text
    assert "`chunk_text`" in text
    assert "marked `correct`" in text


def test_the_config_table_lists_retrieval_overlap() -> None:
    text = README.read_text()

    assert "| `retrieval_overlap` |" in text
    assert "the passage and the sample's chunk" in text


def test_the_providers_section_names_score_and_says_python_does_not_ask() -> None:
    text = section("Providers and the cost gate")

    assert "`generate`, `judge` and `score`" in text
    assert "pipeline's answers" in text
    assert (
        "calling `groundset.score` from python sends document text "
        "and your pipeline's answers without asking" in text
    )


def test_the_judge_agreement_figures_are_not_presented_as_covering_scores() -> None:
    text = section("How far can you trust the judge?")

    assert "do not cover scores" in text
