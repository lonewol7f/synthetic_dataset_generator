"""Which models the user is asked about before a run, and when `--yes` may answer for them."""

import ipaddress
from urllib.parse import urlsplit

from pydantic import BaseModel

from groundset.config import DEFAULT_HOSTS, DEFAULT_KEY_ENV, ModelConfig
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


def is_loopback(host: str) -> bool:
    try:
        parts = urlsplit(host)
        name = parts.hostname or ""
        # urllib and urlsplit disagree on where such an address points, so do not trust it.
        if not host.isprintable() or any(char in parts.netloc for char in "@\\%"):
            return False
        return name == "localhost" or ipaddress.ip_address(name).is_loopback
    except ValueError:
        return False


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
