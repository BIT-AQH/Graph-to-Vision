"""Model backend registry. SDK imports and network calls are deferred until generation."""

from .anthropic import AnthropicModel
from .gemini import GeminiModel
from .openai import OpenAIChatModel, OpenAIResponsesModel

MODEL_BACKENDS = {
    "openai-chat": OpenAIChatModel,
    "openai-responses": OpenAIResponsesModel,
    "anthropic": AnthropicModel,
    "google": GeminiModel,
}


def load_model(config):
    backend = config.get("backend")
    if backend not in MODEL_BACKENDS:
        raise ValueError("Unknown model backend")
    return MODEL_BACKENDS[backend](config)
