"""Which models the user is asked about before a run, and when `--yes` may answer for them."""

from pydantic import BaseModel

from groundset.config import DEFAULT_HOSTS, DEFAULT_KEY_ENV, ModelConfig, is_loopback
from groundset.models.printable import printable


class GatedModel(BaseModel):
    role: str
    model: ModelConfig

    @property
    def is_default(self) -> bool:
        """The provider's own key variable, sent to its own host or to this computer."""
        model = self.model
        if model.provider == "openai" and model.api_key_env != DEFAULT_KEY_ENV:
            return False
        return model.host.rstrip("/") == DEFAULT_HOSTS[model.provider] or is_loopback(model.host)

    def describe(self) -> str:
        """One line for the question: role, model, host and which variable holds the key."""
        model = self.model
        line = f"{self.role}: {model.model} at {model.host}"
        if model.provider == "openai":
            line += f", key from ${model.api_key_env}"
        return printable(line)


def gated_models(models: list[tuple[str, ModelConfig]]) -> list[GatedModel]:
    """The (role, model) pairs to ask about.

    Any provider but Ollama may cost money, and any host but this computer receives your text.
    """
    return [
        GatedModel(role=role, model=m)
        for role, m in models
        if m.provider != "ollama" or not is_loopback(m.host)
    ]


def may_skip_question(gated: list[GatedModel], *, yes: bool, trust_config: bool) -> bool:
    return yes and (trust_config or all(g.is_default for g in gated))
