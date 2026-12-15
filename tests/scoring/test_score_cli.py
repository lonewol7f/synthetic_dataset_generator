from pathlib import Path

from typer.testing import CliRunner

from groundset import score
from groundset.cli import app
from groundset.config import load_config
from groundset.models.factory import build_client
from tests.models.fake_server import serve
from tests.scoring.conftest import sample, verdict, write_inputs


def files(tmp_path: Path, host: str, sample_type: str = "factual") -> tuple[Path, Path, Path]:
    config = (
        "generator: {provider: ollama, model: g}\n"
        f"judge: {{provider: ollama, model: judge-model, host: '{host}'}}\n"
    )
    return write_inputs(tmp_path, [sample(1, sample_type), sample(2)], config)


def invoke(*paths: Path) -> tuple[int, str]:
    result = CliRunner().invoke(app, ["score", *map(str, paths[:2]), "--config", str(paths[2])])
    return result.exit_code, result.output


def test_score_prints_the_header_and_overall_line_and_exits_0_whatever_the_score(
    tmp_path: Path,
) -> None:
    with serve({"message": {"content": verdict(False)}}) as server:
        paths = files(tmp_path, f"http://127.0.0.1:{server.server_port}")

        code, output = invoke(*paths)

    assert code == 0
    assert "Correct answers (judge: judge-model)" in output
    assert "overall  0/2   0%" in output


def test_the_library_returns_the_counts_the_command_prints(tmp_path: Path) -> None:
    with serve({"message": {"content": verdict(True)}}) as server:
        benchmark, answers, config = files(tmp_path, f"http://127.0.0.1:{server.server_port}")
        _, output = invoke(benchmark, answers, config)
        result = score(benchmark, answers, config, build_client(load_config(config).judge))

    assert (result.correct, result.total) == (2, 2)
    assert "overall  2/2 100%" in output


def test_a_benchmark_with_unanswerable_samples_exits_1_with_one_line_and_no_call(
    tmp_path: Path,
) -> None:
    with serve({"message": {"content": verdict(True)}}) as server:
        paths = files(tmp_path, f"http://127.0.0.1:{server.server_port}", "unanswerable")

        code, output = invoke(*paths)

    assert code == 1
    assert len(output.strip().splitlines()) == 1
    assert server.requests == []
