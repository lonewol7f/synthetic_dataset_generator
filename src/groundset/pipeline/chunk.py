import hashlib
import re
from pathlib import Path

from pypdf import PdfReader

from groundset.pipeline.records import Chunk


class EmptyPageError(Exception):
    """A PDF page has no extractable text. groundset does no OCR."""


SOURCE_SUFFIXES = {".md", ".pdf"}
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


def _pdf_text(path: Path) -> str:
    pages: list[str] = []
    for number, page in enumerate(PdfReader(path).pages, start=1):
        text = (page.extract_text() or "").strip()
        if not text:
            raise EmptyPageError(
                f"{path.name} page {number} has no extractable text. "
                "OCR is needed; groundset reads text-based PDFs only."
            )
        pages.append(text)
    return "\n\n".join(pages)


def chunk_document(path: Path, token_cap: int) -> list[Chunk]:
    text = _pdf_text(path) if path.suffix.lower() == ".pdf" else path.read_text()
    texts = [
        piece
        for section in _sections(text)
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
