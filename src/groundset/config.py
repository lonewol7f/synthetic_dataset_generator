import ipaddress
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

GeneratedType = Literal["factual", "reasoning", "false_premise", "unanswerable"]
ExportFormat = Literal["jsonl", "csv", "parquet", "hf"]
DEFAULT_HOSTS = {"ollama": "http://localhost:11434", "openai": "https://api.openai.com/v1"}
DEFAULT_KEY_ENV = "OPENAI_API_KEY"


class ConfigError(Exception):
    """The config file is missing, unreadable or has invalid values."""


def is_loopback(url: str) -> bool:
    try:
        parts = urlsplit(url)
        name = parts.hostname or ""
        # urlsplit and the code that opens the connection can read such an address differently.
        if not url.isprintable() or any(char in parts.netloc for char in "@\\%"):
            return False
        return name == "localhost" or ipaddress.ip_address(name).is_loopback
    except ValueError:
        return False


class ModelConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    provider: Literal["ollama", "openai"]
    model: str = Field(min_length=1)
    host: str = ""
    api_key_env: str = ""
    # Ollama only: false turns off a thinking model's reasoning; unset keeps the model default.
    think: bool | None = None
    # Unset keeps the model default, except for the judge, which defaults to 0.
    temperature: float | None = Field(default=None, ge=0, le=2)

    @field_validator("host")
    @classmethod
    def _https_unless_loopback(cls, host: str) -> str:
        """Documents and keys must not cross the network in cleartext."""
        if not host:
            return host
        try:
            scheme = urlsplit(host).scheme
        except ValueError:
            scheme = ""  # not a URL at all; the message below says what one looks like
        if scheme == "https" or (scheme == "http" and is_loopback(host)):
            return host
        raise ValueError(
            "use https://. Only a host on this computer, such as localhost, may use http://"
        )

    @model_validator(mode="after")
    def _provider_defaults(self) -> "ModelConfig":
        if self.think is not None and self.provider != "ollama":
            raise ValueError("think is only supported for provider: ollama")
        self.host = self.host or DEFAULT_HOSTS[self.provider]
        if self.provider == "openai":
            self.api_key_env = self.api_key_env or DEFAULT_KEY_ENV
        return self


# Each sample type has its own rubric, so each is scored on its own criteria (PROCESS.md).
CRITERIA_BY_TYPE: dict[str, tuple[str, ...]] = {
    "factual": ("faithfulness", "clarity", "answer_correctness"),
    "reasoning": ("faithfulness", "clarity", "answer_correctness"),
    "false_premise": ("premise_contradicted", "premise_corrected"),
    "unanswerable": ("answer_absent", "on_topic", "declines_to_answer"),
}
ALL_CRITERIA = {name for names in CRITERIA_BY_TYPE.values() for name in names}
DEFAULT_MIN_SCORE = 4


class Config(BaseModel):
    model_config = ConfigDict(extra="forbid")

    generator: ModelConfig
    judge: ModelConfig
    chunk_token_cap: int = Field(default=400, gt=0)
    type_mix: dict[GeneratedType, float] = {"factual": 1.0}
    target_samples: int = Field(default=50, gt=0)
    overgenerate: float = Field(default=1.25, ge=1)
    judge_thresholds: dict[str, int] = {}
    dedup_threshold: float = Field(default=0.90, gt=0, le=1)
    # `score`: the share of the shorter text's five-word sequences that must occur in the longer.
    retrieval_overlap: float = Field(default=0.5, gt=0, le=1)
    seed_file: Path | None = None
    export_formats: list[ExportFormat] = ["jsonl"]
    max_calls: int | None = Field(default=None, gt=0)
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    @model_validator(mode="after")
    def _repeatable_judge(self) -> "Config":
        """Verdicts should not change between runs; an explicit `temperature: null` opts out."""
        if "temperature" not in self.judge.model_fields_set:
            self.judge = self.judge.model_copy(update={"temperature": 0.0})
        return self

    @field_validator("judge_thresholds")
    @classmethod
    def _known_criteria(cls, thresholds: dict[str, int]) -> dict[str, int]:
        unknown = sorted(set(thresholds) - ALL_CRITERIA)
        if unknown:
            known = ", ".join(sorted(ALL_CRITERIA))
            raise ValueError(f"unknown judge criterion {unknown[0]}. Choose from: {known}")
        if any(not 1 <= score <= 5 for score in thresholds.values()):
            raise ValueError("judge_thresholds scores must be from 1 to 5")
        return thresholds

    def min_score(self, criterion: str) -> int:
        """The lowest score a sample may get on this criterion (default 4)."""
        return self.judge_thresholds.get(criterion, DEFAULT_MIN_SCORE)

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
