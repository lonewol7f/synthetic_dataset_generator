import hashlib
import re
from pathlib import Path

from groundset.pipeline.records import Chunk

_HEADING = re.compile(r"^#{1,6}\s")
_FENCE = re.compile(r"^(```|~~~)")


def _sections(markdown: str) -> list[str]:
    """Split on headings, ignoring lines inside code fences."""
    sections: list[list[str]] = [[]]
    in_fence = False
    for line in markdown.splitlines():
        if _FENCE.match(line):
            in_fence = not in_fence
        if not in_fence and _HEADING.match(line) and sections[-1]:
            sections.append([])
        sections[-1].append(line)
    return ["\n".join(lines).strip() for lines in sections]


def _has_body(section: str) -> bool:
    lines = section.splitlines()
    return any(line.strip() and not _HEADING.match(line) for line in lines)


def _cap(section: str, token_cap: int) -> list[str]:
    """Pack paragraphs up to the cap; split an oversized paragraph by words. No overlap.

    Tokens are approximated as whitespace-separated words, which avoids a tokenizer dependency.
    """
    pieces: list[str] = []
    current: list[str] = []
    size = 0
    for paragraph in section.split("\n\n"):
        words = paragraph.split()
        if not words:
            continue
        if size + len(words) > token_cap and current:
            pieces.append("\n\n".join(current))
            current, size = [], 0
        if len(words) > token_cap:
            pieces.extend(
                " ".join(words[i : i + token_cap]) for i in range(0, len(words), token_cap)
            )
            continue
        current.append(paragraph.strip())
        size += len(words)
    if current:
        pieces.append("\n\n".join(current))
    return pieces


def chunk_document(path: Path, token_cap: int) -> list[Chunk]:
    texts = [
        piece
        for section in _sections(path.read_text())
        if _has_body(section)
        for piece in _cap(section, token_cap)
    ]
    return [
        Chunk(
            id=f"{path.stem}-{position:03d}-{hashlib.sha1(text.encode()).hexdigest()[:6]}",
            source_document=path.name,
            text=text,
            position=position,
        )
        for position, text in enumerate(texts)
    ]
