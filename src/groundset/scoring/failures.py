"""Write the failures of a score as one Markdown file that is safe to open."""

import re
from collections.abc import Sequence
from typing import get_args

from groundset.models.printable import printable
from groundset.pipeline.records import ExportedSample, SampleType
from groundset.scoring.records import AnswerVerdict

FAILURES = "failures.md"
NO_ANSWER = "No answer was given."

LINE_SEPARATOR = chr(0x2028)
PARAGRAPH_SEPARATOR = chr(0x2029)
# The line ends that `str.splitlines` knows, besides "\n".
LINE_BREAKS = re.compile(f"\r\n|[\r\x0b\x0c\x1c-\x1e\x85{LINE_SEPARATOR}{PARAGRAPH_SEPARATOR}]")


def _readable(text: str) -> str:
    """Line breaks become "\\n", tabs and other whitespace become spaces, control characters go.

    Words must not run together: "\\r", U+2028 and the like end a line, a tab indents, and a
    no-break space is a space. Only then are the characters that are not printable dropped.
    """
    lines = LINE_BREAKS.sub("\n", text).expandtabs(8)
    spaced = "".join(" " if c.isspace() and c != "\n" else c for c in lines)
    return printable(spaced, keep_newlines=True)


def _block(text: str) -> str:
    """Untrusted text as a code block, so no Markdown or HTML in it can act.

    The fence is longer than any run of backticks in the text, so the text cannot close it.
    Every line break in the text is a "\\n", so no line can start outside the block.
    """
    clean = _readable(text)
    longest = max((len(run) for run in re.findall(r"`+", clean)), default=0)
    fence = "`" * max(3, longest + 1)
    return f"{fence}\n{clean}\n{fence}"


def _failure(number: int, sample: ExportedSample, saved: AnswerVerdict) -> str:
    missing = saved.verdict == "missing"
    fields = [
        ("Id", _block(sample.id)),
        ("Question", _block(sample.question)),
        ("Gold answer", _block(sample.answer)),
        ("Pipeline answer", NO_ANSWER if missing else _block(saved.pipeline_answer)),
        *([] if missing else [("Reason", _block(saved.rationale))]),
        ("Source document", _block(sample.source_document)),
    ]
    return "\n\n".join([f"### Failure {number}", *(f"**{name}**\n{body}" for name, body in fields)])


def failures_markdown(samples: Sequence[ExportedSample], verdicts: Sequence[AnswerVerdict]) -> str:
    """Every not-correct and missing sample by type; a sample with no verdict is not a failure.

    A verdict whose id is not among `samples` (an older benchmark) is left out: without the
    sample there is no question, gold answer or source document to show.
    """
    by_id = {v.id: v for v in verdicts}
    parts = ["# Failures"]
    listed = False
    for sample_type in get_args(SampleType):
        wrong = [
            (s, by_id[s.id])
            for s in samples
            if s.sample_type == sample_type
            and s.id in by_id
            and by_id[s.id].verdict in ("not_correct", "missing")
        ]
        if wrong:
            listed = True
            parts.append(f"## {sample_type}")
            parts += [_failure(n, s, v) for n, (s, v) in enumerate(wrong, start=1)]
    if not listed:
        parts.append("No failures.")
    return "\n\n".join(parts) + "\n"
