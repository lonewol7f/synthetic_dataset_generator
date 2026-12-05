from pathlib import Path

import pytest

from groundset.models.client import ModelClient
from groundset.models.stub import StubBackend
from groundset.pipeline.chunk import EmptyPageError
from groundset.pipeline.runner import run
from tests.pipeline.conftest import judge_reply, make_config, read_jsonl, reply


def test_a_text_pdf_goes_through_run_and_produces_chunks_and_samples(
    pump_pdf: Path, tmp_path: Path
) -> None:
    run_dir = tmp_path / "run-1"
    gen = ModelClient(StubBackend([reply("How fast does the Zephyr Pump move water?", "40 l/min")]))

    result = run(
        make_config(),
        [pump_pdf],
        gen,
        run_dir,
        judge_client=ModelClient(StubBackend([judge_reply()])),
    )

    chunks = read_jsonl(run_dir / "chunks.jsonl")
    assert len(chunks) == 1
    assert chunks[0]["source_document"] == "pump.pdf"
    assert "Zephyr Pump moves 40 litres" in str(chunks[0]["text"])
    assert "Replace the filter" in str(chunks[0]["text"])
    assert result.accepted == 1


def test_pdf_chunks_have_a_stable_id(pump_pdf: Path, tmp_path: Path) -> None:
    ids = []
    for name in ("run-1", "run-2"):
        run(
            make_config(),
            [pump_pdf],
            ModelClient(StubBackend([reply("Q?", "A")])),
            tmp_path / name,
            judge_client=ModelClient(StubBackend([judge_reply()])),
        )
        ids.append([c["id"] for c in read_jsonl(tmp_path / name / "chunks.jsonl")])

    assert ids[0] == ids[1]


def test_a_page_with_no_text_stops_ingestion_naming_the_file_and_page(
    blank_page_pdf: Path, tmp_path: Path
) -> None:
    with pytest.raises(EmptyPageError, match=r"blank_page\.pdf.*page 2.*OCR"):
        run(
            make_config(),
            [blank_page_pdf],
            ModelClient(StubBackend([])),
            tmp_path / "run-1",
            judge_client=ModelClient(StubBackend([])),
        )
