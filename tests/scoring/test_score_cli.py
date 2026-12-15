import json
from pathlib import Path

from typer.testing import CliRunner

from groundset import score
from groundset.cli import app
from groundset.config import load_config
from groundset.models.factory import build_client
from tests.models.fake_server import serve
from tests.scoring.conftest import sample, saved_verdicts, verdict, write_inputs


def local_config(host: str) -> str:
    return (
        "generator: {provider: ollama, model: g}\n"
        f"judge: {{provider: ollama, model: judge-model, host: '{host}'}}\n"
    )


def files(tmp_path: Path, host: str, sample_type: str = "factual") -> tuple[Path, Path, Path]:
    return write_inputs(tmp_path, [sample(1, sample_type), sample(2)], local_config(host))


def run_score(*paths: Path, flags: tuple[str, ...] = ()) -> tuple[int, list[str]]:
    args = ["score", *map(str, paths[:2]), "--config", str(paths[2]), *flags]
    result = CliRunner().invoke(app, args)
    return result.exit_code, result.output.splitlines()


def invoke(*paths: Path, flags: tuple[str, ...] = ()) -> tuple[int, list[str]]:
    code, lines = run_score(*paths, flags=flags)
    return code, [" ".join(line.split()) for line in lines]


def test_score_prints_the_header_and_overall_line_and_exits_0_whatever_the_score(
    tmp_path: Path,
) -> None:
    with serve({"message": {"content": verdict(False)}}) as server:
        paths = files(tmp_path, f"http://127.0.0.1:{server.server_port}")

        code, lines = invoke(*paths)

    assert code == 0
    assert lines[0] == "Correct answers (judge: judge-model)"
    assert lines[-1] == "overall 0/2 0% missing: 0 no verdict: 0"


def test_the_library_returns_the_counts_the_command_prints(tmp_path: Path) -> None:
    with serve({"message": {"content": verdict(True)}}) as server:
        benchmark, answers, config = files(tmp_path, f"http://127.0.0.1:{server.server_port}")
        _, lines = invoke(benchmark, answers, config)
        result = score(benchmark, answers, config, build_client(load_config(config).judge))

    assert (result.overall.correct, result.overall.counted) == (2, 2)
    assert lines[-1] == "overall 2/2 100% missing: 0 no verdict: 0"


def test_the_table_has_a_line_for_each_type_present_and_counts_the_missing_answer(
    tmp_path: Path,
) -> None:
    with serve({"message": {"content": verdict(True)}}) as server:
        paths = files(tmp_path, f"http://127.0.0.1:{server.server_port}", "unanswerable")
        answers = paths[1]
        factual_answer = answers.read_text().splitlines()[1]
        answers.write_text(factual_answer + "\n")

        code, lines = invoke(*paths)

    assert code == 0
    assert lines[1:] == [
        "factual 1/1 100%",
        "unanswerable 0/1 0%",
        "overall 1/2 50% missing: 1 no verdict: 0",
    ]
    assert len(server.requests) == 1


def test_the_table_lines_up_the_slashes_and_percentages_as_the_spec_shows(
    tmp_path: Path,
) -> None:
    samples = [sample(i) for i in range(1, 101)] + [sample(101, "false_premise")]
    with serve({"message": {"content": verdict(True)}}) as server:
        config = local_config(f"http://127.0.0.1:{server.server_port}")
        (tmp_path / "wide").mkdir()
        outputs = []
        for folder, chosen in (
            (tmp_path, samples[:2] + samples[100:]),
            (tmp_path / "wide", samples),
        ):
            _, lines = run_score(*write_inputs(folder, chosen, config))
            outputs.append(lines[1:])

    assert outputs[0] == [
        "  factual        2/2   100%",
        "  false_premise  1/1   100%",
        "  overall        3/3   100%   missing: 0  no verdict: 0",
    ]
    assert outputs[1] == [
        "  factual       100/100  100%",
        "  false_premise   1/1    100%",
        "  overall       101/101  100%   missing: 0  no verdict: 0",
    ]


def test_a_benchmark_where_every_sample_has_no_verdict_prints_a_result_and_exits_0(
    tmp_path: Path,
) -> None:
    with serve({"message": {"content": "not json"}}) as server:
        paths = files(tmp_path, f"http://127.0.0.1:{server.server_port}")

        code, lines = invoke(*paths)

    assert code == 0
    assert lines[-1] == "overall 0/0 0% missing: 0 no verdict: 2"
    assert [v["raw_text"] for v in saved_verdicts(tmp_path)] == ["not json", "not json"]


def test_force_judges_every_sample_again_and_a_plain_second_call_does_not(tmp_path: Path) -> None:
    with serve({"message": {"content": verdict(True)}}) as server:
        paths = files(tmp_path, f"http://127.0.0.1:{server.server_port}")
        _, first = invoke(*paths)

        _, second = invoke(*paths)
        assert len(server.requests) == 2
        code, forced = invoke(*paths, flags=("--force",))

    assert (code, len(server.requests)) == (0, 4)
    assert first == second == forced


def test_a_mistake_in_the_answers_file_is_one_clean_line_and_exit_1(tmp_path: Path) -> None:
    paths = write_inputs(tmp_path, [sample(1)])
    hostile = {"id": "a\nb\x1b[31m", "question": "Question 1?", "answer": "A"}
    paths[1].write_text(json.dumps(hostile) + "\n")

    code, lines = run_score(*paths)

    assert code == 1
    assert len(lines) == 1
    assert lines[0].startswith("Answers file line 1 has the id ")
    assert "\x1b" not in lines[0]
    assert "not in the benchmark" in lines[0]


def test_a_missing_benchmark_or_answers_file_is_one_line_and_exit_1(tmp_path: Path) -> None:
    benchmark, answers, config = write_inputs(tmp_path, [sample(1)])
    benchmark.unlink()
    code, lines = run_score(benchmark, answers, config)
    assert (code, len(lines)) == (1, 1)
    assert lines[0].startswith("Cannot read the benchmark file ")

    benchmark, answers, config = write_inputs(tmp_path, [sample(1)])
    answers.unlink()
    code, lines = run_score(benchmark, answers, config)
    assert (code, len(lines)) == (1, 1)
    assert lines[0].startswith("Cannot read the answers file ")
