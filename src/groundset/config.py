from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

GeneratedType = Literal["factual", "reasoning"]


class ConfigError(Exception):
    """The config file is missing, unreadable or has invalid values."""


class ModelConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    provider: Literal["ollama"]
    model: str = Field(min_length=1)
    host: str = "http://localhost:11434"


class JudgeThresholds(BaseModel):
    """Minimum score per criterion; a sample below any one of them is rejected."""

    model_config = ConfigDict(extra="forbid")

    faithfulness: int = Field(default=4, ge=1, le=5)
    clarity: int = Field(default=4, ge=1, le=5)
    answer_correctness: int = Field(default=4, ge=1, le=5)


class Config(BaseModel):
    model_config = ConfigDict(extra="forbid")

    generator: ModelConfig
    judge: ModelConfig
    chunk_token_cap: int = Field(default=400, gt=0)
    type_mix: dict[GeneratedType, float] = {"factual": 1.0}
    target_samples: int = Field(default=50, gt=0)
    overgenerate: float = Field(default=1.25, ge=1)
    judge_thresholds: JudgeThresholds = JudgeThresholds()
    dedup_threshold: float = Field(default=0.90, gt=0, le=1)
    seed_file: Path | None = None
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    @field_validator("type_mix")
    @classmethod
    def _proportions_sum_to_one(cls, mix: dict[GeneratedType, float]) -> dict[GeneratedType, float]:
        if not mix or any(share <= 0 for share in mix.values()):
            raise ValueError("type_mix needs at least one type, each with a share above 0")
        if abs(sum(mix.values()) - 1) > 1e-6:
            raise ValueError(f"type_mix proportions must sum to 1, got {sum(mix.values()):g}")
        return mix


def load_config(path: Path) -> Config:
    try:
        text = path.read_text()
    except OSError as err:
        raise ConfigError(f"Cannot read config file {path}: {err.strerror}") from err
    try:
        return Config.model_validate(yaml.safe_load(text))
    except (yaml.YAMLError, ValidationError) as err:
        raise ConfigError(f"Invalid config in {path}:\n{err}") from err
