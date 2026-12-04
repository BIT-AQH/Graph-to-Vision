"""Claude inference through the native Anthropic Messages API."""

from .base import BaseModel, ModelResponse


class AnthropicModel(BaseModel):
    def _generate(self, prompt, pictures, *, schema=None, system=None):
        if self.client is None:
            from anthropic import Anthropic
            self.client = Anthropic(**self.client_options())
        options = self.generation_options()
        content = self.ordered_content({"type": "text", "text": prompt}, [
            {"type": "image", "source": {"type": "base64", "media_type": mime,
                                         "data": raw}} for mime, raw in pictures])
        if system:
            options["system"] = system
        response = self.client.messages.create(
            messages=[{"role": "user", "content": content}],
            max_tokens=self.config.get("max_tokens", 2048), **options)
        return ModelResponse("".join(p.text for p in response.content if p.type == "text"),
                             response.model, response.stop_reason or "")
