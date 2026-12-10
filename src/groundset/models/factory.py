from groundset.config import ModelConfig
from groundset.models.client import ModelClient
from groundset.models.ollama import OllamaBackend
from groundset.models.openai import OpenAICompatBackend


def build_client(model: ModelConfig) -> ModelClient:
    if model.provider == "openai":
        return ModelClient(
            OpenAICompatBackend(
                model.model,
                model.host,
                api_key_env=model.api_key_env,
                temperature=model.temperature,
            )
        )
    return ModelClient(
        OllamaBackend(
            model=model.model, host=model.host, think=model.think, temperature=model.temperature
        )
    )
