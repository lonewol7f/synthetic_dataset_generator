"""Decide whether a pipeline's retrieved passages hold a sample's source text."""

import re

WORDS_PER_SEQUENCE = 5


def _words(text: str) -> list[str]:
    return re.findall(r"[^\W_]+", text.lower())  # `_` is Markdown emphasis, not a letter


def _sequences(words: list[str]) -> set[tuple[str, ...]]:
    return {
        tuple(words[i : i + WORDS_PER_SEQUENCE]) for i in range(len(words) - WORDS_PER_SEQUENCE + 1)
    }


def _matches(passage: str, chunk: str, overlap: float) -> bool:
    shorter, longer = sorted((_words(passage), _words(chunk)), key=len)
    if not shorter:  # an empty sequence is "contained" in everything
        return False
    if len(shorter) < WORDS_PER_SEQUENCE:  # whole words: "art" is not in "party"
        return f" {' '.join(shorter)} " in f" {' '.join(longer)} "
    sequences = _sequences(shorter)
    return len(sequences & _sequences(longer)) / len(sequences) >= overlap


def found_in(passages: list[str], chunk: str, overlap: float) -> bool:
    """True when a passage has `overlap` of its five-word sequences in the chunk, or the reverse."""
    return any(_matches(passage, chunk, overlap) for passage in passages)
