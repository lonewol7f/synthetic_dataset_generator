from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from groundset.config import GeneratedType


class SeedError(Exception):
    """The seed file is missing or has an invalid line."""


class _SeedLine(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=1)
    answer: str = Field(min_length=1)
    sample_type: GeneratedType


class Seed(_SeedLine):
    """A hand-written example of the wanted style. Never grounding text (ADR-0002)."""

    id: str


def load_seeds(path: Path | None) -> list[Seed]:
    if path is None:
        return []
    try:
        lines = path.read_text().splitlines()
    except OSError as err:
        raise SeedError(
            f"Cannot read seed file {path}: {err.strerror}. Check seed_file in your config."
        ) from err
    seeds: list[Seed] = []
    for number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            parsed = _SeedLine.model_validate_json(line)
        except ValidationError as err:
            raise SeedError(
                f"Invalid seed in {path} on line {number}: {err}\n"
                'Each line needs {"question": ..., "answer": ..., "sample_type": ...}.'
            ) from err
        seeds.append(Seed(id=f"seed-{len(seeds)}", **parsed.model_dump()))
    return seeds
