"""OpenAI Responses and compatible chat backends, including local vLLM servers."""

from .base import BaseModel, ModelResponse


class OpenAIModel(BaseModel):
    def get_client(self):
        if self.client is None:
            from openai import OpenAI
            self.client = OpenAI(**self.client_options())
        return self.client


class OpenAIChatModel(OpenAIModel):
    def _generate(self, prompt, pictures, *, schema=None, system=None):
        c, options = self.config, self.generation_options()
        content = self.ordered_content({"type": "text", "text": prompt}, [
            {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{raw}",
             "detail": c.get("image_detail", "auto")}} for mime, raw in pictures])
        messages = [{"role": "system", "content": system}] if system else []
        messages.append({"role": "user", "content": content})
        if c.get("seed") is not None:
            options["seed"] = c["seed"]
        if c.get("extra_body"):
            options["extra_body"] = c["extra_body"]
        if schema:
            options["response_format"] = {"type": "json_schema", "json_schema": {
                "name": "result", "strict": True, "schema": schema}}
        response = self.get_client().chat.completions.create(
            messages=messages, max_tokens=c.get("max_tokens", 2048), **options)
        choice = response.choices[0]
        return ModelResponse(choice.message.content or "", response.model, choice.finish_reason or "")


class OpenAIResponsesModel(OpenAIModel):
    def _generate(self, prompt, pictures, *, schema=None, system=None):
        c, options = self.config, self.generation_options()
        content = self.ordered_content({"type": "input_text", "text": prompt}, [
            {"type": "input_image", "image_url": f"data:{mime};base64,{raw}",
             "detail": c.get("image_detail", "auto")} for mime, raw in pictures])
        if schema:
            options["text"] = {"format": {"type": "json_schema", "name": "result",
                                          "schema": schema, "strict": True}}
        if system:
            options["instructions"] = system
        response = self.get_client().responses.create(
            input=[{"role": "user", "content": content}],
            max_output_tokens=c.get("max_tokens", 2048), **options)
        return ModelResponse(response.output_text, response.model, response.status)
