"""Gemini inference through the Google GenAI SDK."""

import base64

from .base import BaseModel, ModelResponse


class GeminiModel(BaseModel):
    def _generate(self, prompt, pictures, *, schema=None, system=None):
        from google import genai
        from google.genai import types
        c = self.config
        if self.client is None:
            http_options = {"timeout": int(c.get("timeout", 180) * 1000)}
            if self.url:
                http_options["base_url"] = self.url
            self.client = genai.Client(api_key=self.key, http_options=http_options)
        content = self.ordered_content(types.Part.from_text(text=prompt), [
            types.Part.from_bytes(data=base64.b64decode(raw), mime_type=mime)
            for mime, raw in pictures])
        options = {"max_output_tokens": c.get("max_tokens", 2048)}
        if c.get("temperature") is not None:
            options["temperature"] = c["temperature"]
        if system:
            options["system_instruction"] = system
        if schema:
            options.update(response_mime_type="application/json", response_json_schema=schema)
        response = self.client.models.generate_content(model=self.model, contents=content, config=options)
        finish = response.candidates[0].finish_reason.name if response.candidates else "blocked"
        return ModelResponse(response.text or "", getattr(response, "model_version", None) or self.model, finish)
