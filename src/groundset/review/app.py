"""Streamlit review app: one judged sample at a time, with its chunk and judge scores.

Started by `groundset review RUN_DIR`; all reading and writing goes through
`groundset.pipeline.review`.

Anything read from the run directory goes through `st.text` or `st.code`: most other widgets
render Markdown, and an image link there would make the browser call an outside host.
"""

import sys
from pathlib import Path
from typing import Literal

import streamlit as st

from groundset.pipeline.review import ReviewDecision, review_items, save_decision
from groundset.pipeline.stages import CHUNKS, JUDGED
from groundset.pipeline.store import MissingInputError


def _show(text: str, height: int | Literal["content"] = "content") -> None:
    """Show model text exactly as stored: no markdown, long lines wrapped."""
    with st.container(height=height, border=False):
        st.code(text, language=None, wrap_lines=True)


def main(run_dir: Path) -> None:
    st.set_page_config(page_title="groundset review", layout="centered")
    try:
        items = review_items(run_dir, JUDGED, CHUNKS)
    except MissingInputError as err:
        st.text(str(err))  # plain text: the message holds the run directory's path
        return
    except (OSError, ValueError) as err:
        st.error("Cannot read this run.")
        _show(f"{run_dir}\n{err!r}")
        return
    if not items:
        st.info("No judged samples to review.")
        return

    if "position" not in st.session_state:
        undecided = [n for n, i in enumerate(items) if i.decision is None]
        st.session_state["position"] = undecided[0] if undecided else 0
    position = min(st.session_state["position"], len(items) - 1)
    item = items[position]
    sample, decision = item.sample, item.decision
    reviewed = sum(1 for i in items if i.decision)

    question = (decision.question if decision else None) or sample.question
    answer = (decision.answer if decision else None) or sample.answer

    st.text(f"Sample {position + 1} of {len(items)} · {reviewed} reviewed · {run_dir.name}")
    st.subheader(sample.sample_type.replace("_", " ").title())
    if decision:
        with st.container(border=True):
            st.info(f"Decision saved: {decision.verdict}")
            if decision.note:
                _show(f"Reason: {decision.note}")

    st.markdown("#### Question" + (" (edited)" if question != sample.question else ""))
    _show(question)
    st.markdown("#### Answer" + (" (edited)" if answer != sample.answer else ""))
    _show(answer)

    with st.expander("Source chunk", expanded=True):
        st.text(f"{item.chunk.source_document} · chunk {item.chunk.position}")
        _show(item.chunk.text, height=240)

    st.markdown("#### Judge scores")
    if not sample.scores:
        st.text("No judge scores for this sample.")
    for criterion, criterion_score in sample.scores.items():
        with st.container(border=True):
            st.text(f"{criterion}: {criterion_score.score}/5")
            _show(criterion_score.rationale)

    def decided(new: ReviewDecision) -> None:
        save_decision(run_dir, new)
        st.session_state["position"] = min(position + 1, len(items) - 1)
        st.rerun()

    if st.button("Accept", key=f"accept-{sample.id}", type="primary"):
        decided(ReviewDecision(sample_id=sample.id, verdict="accept"))

    with st.form(f"reject-{sample.id}"):
        note = st.text_input("Reason for rejecting")
        if st.form_submit_button("Reject"):
            if not note.strip():
                st.error("Say why you are rejecting this sample.")
            else:
                decided(ReviewDecision(sample_id=sample.id, verdict="reject", note=note.strip()))

    with st.form(f"edit-{sample.id}"):
        new_question = st.text_area("Edit question", value=question)
        new_answer = st.text_area("Edit answer", value=answer)
        if st.form_submit_button("Save edit"):
            if not new_question.strip() or not new_answer.strip():
                st.error("The question and the answer cannot be empty.")
            elif new_question == sample.question and new_answer == sample.answer:
                st.warning("Nothing differs from the original text.")
            else:
                decided(
                    ReviewDecision(
                        sample_id=sample.id,
                        verdict="edit",
                        question=new_question if new_question != sample.question else None,
                        answer=new_answer if new_answer != sample.answer else None,
                    )
                )

    previous, following = st.columns(2)
    if previous.button("Previous", disabled=position == 0):
        st.session_state["position"] = position - 1
        st.rerun()
    if following.button("Next", disabled=position == len(items) - 1):
        st.session_state["position"] = position + 1
        st.rerun()


# Streamlit runs this file as __main__; a test imports it and calls main itself.
if __name__ == "__main__" and len(sys.argv) > 1:
    main(Path(sys.argv[1]))
