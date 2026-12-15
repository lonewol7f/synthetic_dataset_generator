import json
from pathlib import Path

import pytest

from tests.scoring.conftest import sample, verdict
from tests.scoring.test_score import Setup, older_than


def failures_text(tmp_path: Path) -> str:
    return (tmp_path / "answers.score" / "failures.md").read_text()


def with_answer(setup: Setup, index: int, answer: str) -> None:
    """Put `answer` on the answers line of sample `index`, whatever it held."""
    lines = [json.loads(line) for line in setup.answers.read_text().split("\n") if line]
    lines[index - 1]["answer"] = answer
    setup.answers.write_text("".join(json.dumps(line) + "\n" for line in lines))


def test_failures_md_lists_each_wrong_and_missing_sample_by_type_and_no_correct_one(
    tmp_path: Path,
) -> None:
    samples = [sample(1), sample(2), sample(3, "false_premise"), sample(4, "unanswerable")]
    setup = Setup(tmp_path, samples)
    with_answer(setup, 4, "  ")

    result, _ = setup.run([verdict(True), verdict(False), verdict(False)])

    text = failures_text(tmp_path)
    assert result.failures_path == tmp_path / "answers.score" / "failures.md"
    assert "Question 2?" in text and "Gold 2" in text and "Pipeline s2" in text
    assert "because" in text and "doc.md" in text
    assert "Question 3?" in text and "Question 4?" in text and "No answer was given." in text
    assert "Question 1?" not in text and "Pipeline s1" not in text
    headings = [line for line in text.split("\n") if line.startswith("## ")]
    assert headings == ["## factual", "## false_premise", "## unanswerable"]


def test_a_sample_with_no_verdict_is_not_listed_as_a_failure(tmp_path: Path) -> None:
    setup = Setup(tmp_path, [sample(1), sample(2)])

    setup.run(["bad", "worse", verdict(False)])

    text = failures_text(tmp_path)
    assert "Question 1?" not in text
    assert "Question 2?" in text


def test_with_nothing_wrong_the_file_is_still_written_and_says_so(tmp_path: Path) -> None:
    setup = Setup(tmp_path, [sample(1)])

    setup.run([verdict(True)])

    assert failures_text(tmp_path).count("No failures.") == 1
    assert "Question 1?" not in failures_text(tmp_path)


def test_untrusted_text_stays_inside_code_blocks_whatever_it_holds(tmp_path: Path) -> None:
    nasty = "# Heading\n[a](http://x)\n![i](http://y)\n<script>x</script>\n\n````\n```\nafter"
    hostile_sample = sample(1).model_copy(update={"question": nasty, "answer": nasty})
    setup = Setup(tmp_path, [hostile_sample])
    with_answer(setup, 1, nasty + "\r# escaped?\r\n- item")

    setup.run([json.dumps({"rationale": nasty, "verdict": "not_correct"})])

    text = failures_text(tmp_path)
    inside = False
    fence = ""
    fences = []
    outside = []
    for line in text.split("\n"):
        if inside:
            inside = line != fence
        elif line.startswith("`"):
            fence, inside = line, True
            fences.append(fence)
        else:
            outside.append(line)
    assert not inside
    assert len(fences) == 6  # id, question, gold answer, pipeline answer, reason, source
    assert fences.count("`" * 5) == 4  # one longer than the longest run in the text
    assert all(line.startswith(("# Failures", "## ", "### ", "**")) for line in outside if line)
    assert [line for line in outside if line.startswith("#")] == [
        "# Failures",
        "## factual",
        "### Failure 1",
    ]
    assert "\r" not in text
    assert "- item" in text


def test_control_characters_are_removed_but_newlines_stay(tmp_path: Path) -> None:
    setup = Setup(tmp_path, [sample(1)])
    with_answer(setup, 1, "a\x1b[31mred\x1b[0m\nline two")

    setup.run([verdict(False)])

    text = failures_text(tmp_path)
    assert "\x1b" not in text
    assert "a[31mred[0m\nline two" in text


def test_whitespace_in_an_answer_never_runs_words_together(tmp_path: Path) -> None:
    setup = Setup(tmp_path, [sample(1)])
    with_answer(setup, 1, "if x:\n\treturn\t1\u00a0km\rone\u2028two\r\nend\x0bvt\x1b!")

    setup.run([verdict(False)])

    lines = failures_text(tmp_path).split("\n")
    start = lines.index("**Pipeline answer**") + 2
    block = lines[start : lines.index("```", start)]
    assert block == ["if x:", "        return  1 km", "one", "two", "end", "vt!"]


def test_a_finished_score_called_again_rewrites_a_deleted_failures_file(tmp_path: Path) -> None:
    setup = Setup(tmp_path, [sample(1)])
    first, _ = setup.run([verdict(False)])
    kept = failures_text(tmp_path)
    first.failures_path.unlink()

    _, backend = setup.run([])

    assert backend.prompts == []
    assert failures_text(tmp_path) == kept


def test_an_interrupted_score_leaves_no_old_failures_file_to_pass_for_current(
    tmp_path: Path,
) -> None:
    setup = Setup(tmp_path, [sample(1), sample(2)])
    setup.run([verdict(False), verdict(False)])
    assert "Question 1?" in failures_text(tmp_path)

    with pytest.raises(IndexError):  # the stub has no reply for the second sample
        setup.run([verdict(True)], force=True)

    assert not (tmp_path / "answers.score" / "failures.md").exists()


def test_a_verdict_whose_id_left_the_benchmark_is_left_out_without_a_crash(
    tmp_path: Path,
) -> None:
    setup = Setup(tmp_path, [sample(1), sample(2)])
    setup.run([verdict(False), verdict(False)])
    setup.benchmark.write_text(
        "".join(s.model_dump_json() + "\n" for s in [sample(1)]),
    )
    setup.answers.write_text(
        json.dumps({"id": "s1", "question": "Question 1?", "answer": "Pipeline s1"}) + "\n"
    )
    for path in (setup.benchmark, setup.answers, setup.config):
        older_than(path, tmp_path / "answers.score" / "verdicts.jsonl")

    setup.run([])

    text = failures_text(tmp_path)
    assert "Question 1?" in text and "Question 2?" not in text


def test_a_declined_question_keeps_the_old_failures_file(tmp_path: Path) -> None:
    setup = Setup(tmp_path, [sample(1)])
    setup.run([verdict(False)])
    kept = failures_text(tmp_path)

    def refuse(plan: object) -> None:
        raise SystemExit(1)

    with pytest.raises(SystemExit):
        setup.run([], force=True, before=refuse)

    assert failures_text(tmp_path) == kept
