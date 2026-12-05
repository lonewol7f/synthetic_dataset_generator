from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError


class ConfigError(Exception):
    """The config file is missing, unreadable or has invalid values."""


class ModelConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    provider: Literal["ollama"]
    model: str = Field(min_length=1)
    host: str = "http://localhost:11434"


class Config(BaseModel):
    model_config = ConfigDict(extra="forbid")

    generator: ModelConfig
    judge: ModelConfig
    chunk_token_cap: int = Field(default=400, gt=0)
    samples_per_chunk: int = Field(default=3, gt=0)
    dedup_threshold: float = Field(default=0.90, gt=0, le=1)
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"


def load_config(path: Path) -> Config:
    try:
        text = path.read_text()
    except OSError as err:
        raise ConfigError(f"Cannot read config file {path}: {err.strerror}") from err
    try:
        return Config.model_validate(yaml.safe_load(text))
    except (yaml.YAMLError, ValidationError) as err:
        raise ConfigError(f"Invalid config in {path}:\n{err}") from err
