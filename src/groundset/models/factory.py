from groundset.config import ModelConfig
from groundset.models.client import ModelClient
from groundset.models.ollama import OllamaBackend


def build_client(model: ModelConfig) -> ModelClient:
    return ModelClient(OllamaBackend(model=model.model, host=model.host))
