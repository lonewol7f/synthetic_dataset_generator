import json
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from groundset.models.client import ModelClient
from groundset.models.stub import StubBackend
from groundset.pipeline.review import load_decisions
from groundset.pipeline.runner import run
from tests.pipeline.conftest import FIXTURES, make_config, reply

BEACON = "![x](http://canary.invalid/a)"
DOCUMENT = "**bold** [link](page).md"


def _script(run_dir: str) -> None:
    # AppTest runs this function's source on its own, so it needs its own imports.
    from pathlib import Path

    from groundset.review.app import main

    main(Path(run_dir))


@pytest.fixture
def run_dir(tmp_path: Path) -> Path:
    source = tmp_path / DOCUMENT
    source.write_text((FIXTURES / "tea.md").read_text())
    verdict = {
        name: {"score": 5, "rationale": BEACON}
        for name in ("faithfulness", "clarity", "answer_correctness")
    }
    target = tmp_path / "run"
    run(
        make_config(target_samples=1, overgenerate=1),
        [source],
        ModelClient(StubBackend([reply("How hot?", "80 degrees")])),
        target,
        judge_client=ModelClient(StubBackend([json.dumps(verdict)])),
    )
    return target


def open_app(run_dir: Path) -> AppTest:
    app = AppTest.from_function(_script, args=(str(run_dir),), default_timeout=30).run()
    assert not app.exception
    return app


def as_plain_text(app: AppTest) -> str:
    """Everything shown by widgets that never read Markdown."""
    return "\n".join(element.value for element in [*app.text, *app.code])


def as_markdown(app: AppTest) -> str:
    """Everything shown by widgets that render Markdown."""
    rendered = [*app.markdown, *app.caption, *app.info, *app.error, *app.warning, *app.subheader]
    tables = [table.value.to_string() for table in app.table]
    return "\n".join([*(element.value for element in rendered), *tables])


def test_a_judge_rationale_is_shown_as_plain_text(run_dir: Path) -> None:
    app = open_app(run_dir)

    assert BEACON in as_plain_text(app)
    assert "canary.invalid" not in as_markdown(app)
    assert "faithfulness: 5/5" in as_plain_text(app)


def test_the_source_document_name_is_shown_as_plain_text(run_dir: Path) -> None:
    app = open_app(run_dir)

    assert DOCUMENT in as_plain_text(app)
    assert "**bold**" not in as_markdown(app)


def test_a_saved_rejection_reason_is_shown_as_plain_text(run_dir: Path) -> None:
    app = open_app(run_dir)
    app.text_input[0].input(BEACON)
    next(b for b in app.button if b.label == "Reject").click().run()

    assert f"Reason: {BEACON}" in as_plain_text(app)
    assert "canary.invalid" not in as_markdown(app)


def test_an_unreadable_run_is_reported_as_plain_text(run_dir: Path) -> None:
    (run_dir / "judged.jsonl").write_text(json.dumps({"id": BEACON}) + "\n")

    app = open_app(run_dir)

    assert "Cannot read this run" in as_markdown(app)
    assert "canary.invalid" in as_plain_text(app)
    assert "canary.invalid" not in as_markdown(app)


def test_accept_saves_a_decision(run_dir: Path) -> None:
    app = open_app(run_dir)
    next(b for b in app.button if b.label == "Accept").click().run()

    assert [d.verdict for d in load_decisions(run_dir).values()] == ["accept"]


def test_reject_saves_the_reason(run_dir: Path) -> None:
    app = open_app(run_dir)
    app.text_input[0].input("wrong answer")
    next(b for b in app.button if b.label == "Reject").click().run()

    [decision] = load_decisions(run_dir).values()
    assert (decision.verdict, decision.note) == ("reject", "wrong answer")


def test_edit_saves_the_new_text(run_dir: Path) -> None:
    app = open_app(run_dir)
    app.text_area[0].input("How hot should the water be?")
    next(b for b in app.button if b.label == "Save edit").click().run()

    [decision] = load_decisions(run_dir).values()
    assert (decision.verdict, decision.question) == ("edit", "How hot should the water be?")


@pytest.mark.parametrize(("gone", "stage"), [("chunks.jsonl", "ingest"), ("judged.jsonl", "judge")])
def test_a_missing_run_file_says_which_stage_to_run(run_dir: Path, gone: str, stage: str) -> None:
    (run_dir / gone).unlink()

    app = open_app(run_dir)

    assert f"groundset {stage}" in as_plain_text(app)
    assert "FileNotFoundError" not in as_plain_text(app)


def test_samples_of_chunks_that_are_gone_say_to_run_generate_first(run_dir: Path) -> None:
    (run_dir / "chunks.jsonl").write_text("")

    app = open_app(run_dir)

    text = as_plain_text(app)
    positions = [text.index(f"groundset {name}") for name in ("generate", "dedup", "judge")]
    assert positions == sorted(positions)
    assert "KeyError" not in text
