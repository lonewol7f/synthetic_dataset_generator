import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from groundset import score
from groundset.cli import app
from groundset.config import load_config
from groundset.models.factory import build_client
from tests.models.fake_server import serve
from tests.scoring.conftest import sample, saved_verdicts, verdict, write_inputs
from tests.scoring.test_score import older_than


def local_config(host: str) -> str:
    return (
        "generator: {provider: ollama, model: g}\n"
        f"judge: {{provider: ollama, model: judge-model, host: '{host}'}}\n"
    )


def files(tmp_path: Path, host: str, sample_type: str = "factual") -> tuple[Path, Path, Path]:
    return write_inputs(tmp_path, [sample(1, sample_type), sample(2)], local_config(host))


def run_score(
    *paths: Path, flags: tuple[str, ...] = (), user_input: str | None = None
) -> tuple[int, list[str]]:
    args = ["score", *map(str, paths[:2]), "--config", str(paths[2]), *flags]
    result = CliRunner().invoke(app, args, input=user_input)
    lines = result.output.splitlines()
    if lines and lines[-1].startswith("Failures: "):  # checked by its own test
        lines.pop()
    return result.exit_code, lines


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


def with_retrieved(answers: Path, passages: list[list[str] | None]) -> None:
    """Give each answers line its `retrieved` list; None leaves the field out."""
    lines = [json.loads(line) for line in answers.read_text().splitlines()]
    for line, found in zip(lines, passages, strict=True):
        if found is not None:
            line["retrieved"] = found
    answers.write_text("\n".join(json.dumps(line) for line in lines) + "\n")


def test_the_retrieval_lines_follow_the_overall_line_as_the_spec_lays_them_out(
    tmp_path: Path,
) -> None:
    with serve({"message": {"content": verdict(False)}}) as server:
        paths = files(tmp_path, f"http://127.0.0.1:{server.server_port}")
        with_retrieved(paths[1], [["chunk text 1"], ["chunk text 2"]])

        code, lines = run_score(*paths)

    assert code == 0
    assert lines[-2:] == [
        "Source text retrieved: 2/2 (100%)",
        "  Wrong answers with the source text: 2, without it: 0",
    ]


def test_the_field_on_unanswerable_samples_only_prints_zero_of_zero_without_dividing(
    tmp_path: Path,
) -> None:
    with serve({"message": {"content": verdict(False)}}) as server:
        paths = files(tmp_path, f"http://127.0.0.1:{server.server_port}", "unanswerable")
        with_retrieved(paths[1], [["chunk text 1"], None])

        code, lines = run_score(*paths)

    assert code == 0
    assert lines[-2:] == [
        "Source text retrieved: 0/0 (0%)",
        "  Wrong answers with the source text: 0, without it: 0",
    ]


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


def openai_config(host: str, key_env: str = "OPENAI_API_KEY") -> str:
    return (
        "generator: {provider: ollama, model: g}\n"
        f"judge: {{provider: openai, model: judge-model, host: '{host}', api_key_env: {key_env}}}\n"
    )


def openai_reply() -> dict[str, object]:
    return {"choices": [{"message": {"content": verdict(True)}}]}


def test_a_paid_judge_shows_the_estimate_host_and_key_and_no_stops_before_any_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OTHER_SECRET", "dummy-key")
    with serve(openai_reply()) as server:
        host = f"http://127.0.0.1:{server.server_port}/v1"
        paths = write_inputs(tmp_path, [sample(1), sample(2)], openai_config(host, "OTHER_SECRET"))

        code, lines = run_score(*paths, user_input="n\n")

    text = "\n".join(lines)
    assert code == 1
    assert "makes up to about 2 model calls" in text
    assert f"judge: judge-model at {host}, key from $OTHER_SECRET" in text
    assert text.endswith("No model calls were made.")
    assert server.requests == []
    assert not (tmp_path / "answers.score").exists()


def test_an_ollama_judge_on_another_computer_asks_and_a_local_one_does_not(
    tmp_path: Path,
) -> None:
    remote = write_inputs(tmp_path, [sample(1)], local_config("https://gpu.example:11434"))

    code, lines = run_score(*remote, user_input="n\n")

    assert code == 1
    assert "judge: judge-model at https://gpu.example:11434" in "\n".join(lines)
    with serve({"message": {"content": verdict(True)}}) as server:
        (tmp_path / "local").mkdir()
        local = files(tmp_path / "local", f"http://127.0.0.1:{server.server_port}")

        code, lines = run_score(*local)

    assert code == 0
    assert "model calls" not in "\n".join(lines)


@pytest.mark.parametrize(
    ("key_env", "flags", "calls"),
    [
        ("OPENAI_API_KEY", ("--yes",), 1),
        ("OTHER_SECRET", ("--yes",), 0),
        ("OTHER_SECRET", ("--yes", "--trust-config"), 1),
        ("OTHER_SECRET", ("--trust-config",), 0),
    ],
)
def test_yes_and_trust_config_answer_for_the_user_as_they_do_for_judge(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    key_env: str,
    flags: tuple[str, ...],
    calls: int,
) -> None:
    monkeypatch.setenv(key_env, "dummy-key")
    with serve(openai_reply()) as server:
        host = f"http://127.0.0.1:{server.server_port}/v1"
        paths = write_inputs(tmp_path, [sample(1)], openai_config(host, key_env))

        run_score(*paths, flags=flags, user_input="n\n")

    assert len(server.requests) == calls


def test_a_refusal_after_force_keeps_the_verdicts_and_a_finished_score_asks_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "dummy-key")
    with serve(openai_reply()) as server:
        host = f"http://127.0.0.1:{server.server_port}/v1"
        paths = write_inputs(tmp_path, [sample(1)], openai_config(host))
        run_score(*paths, flags=("--yes",))
        saved = saved_verdicts(tmp_path)

        _, again = run_score(*paths)
        code, forced = run_score(*paths, flags=("--force",), user_input="n\n")

    assert "model calls" not in "\n".join(again)
    assert (code, len(server.requests)) == (1, 1)
    assert "No model calls were made." in forced
    assert saved_verdicts(tmp_path) == saved


def test_a_mistake_in_the_answers_file_comes_before_the_question(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "dummy-key")
    paths = write_inputs(tmp_path, [sample(1)], openai_config("http://127.0.0.1:1/v1"))
    paths[1].write_text("not json\n")

    code, lines = run_score(*paths, user_input="y\n")

    assert code == 1
    assert len(lines) == 1
    assert lines[0].startswith("Answers file line 1 ")


def test_the_last_line_names_the_failures_file_it_wrote(tmp_path: Path) -> None:
    with serve({"message": {"content": verdict(False)}}) as server:
        benchmark, answers, config = files(tmp_path, f"http://127.0.0.1:{server.server_port}")
        args = ["score", str(benchmark), str(answers), "--config", str(config)]

        result = CliRunner().invoke(app, args)

    path = tmp_path / "answers.score" / "failures.md"
    assert result.output.splitlines()[-1] == f"Failures: {path}"
    assert "Question 1?" in path.read_text()


def test_two_answers_files_with_one_out_folder_each_print_their_own_result(
    tmp_path: Path,
) -> None:
    with serve({"message": {"content": verdict(True)}}) as server:
        benchmark, answers, config = files(tmp_path, f"http://127.0.0.1:{server.server_port}")
        out = ("--out", str(tmp_path / "shared"))
        _, first = invoke(benchmark, answers, config, flags=out)
        blanks = tmp_path / "blank.jsonl"
        blanks.write_text('{"id": "s1", "question": "Question 1?", "answer": ""}\n')
        older_than(blanks, tmp_path / "shared" / "verdicts.jsonl")

        _, second = invoke(benchmark, blanks, config, flags=out)

    assert first[-1] == "overall 2/2 100% missing: 0 no verdict: 0"
    assert second[-1] == "overall 0/2 0% missing: 2 no verdict: 0"
