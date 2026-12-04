# Adding a Model

## Existing Backends

For a model served by an existing backend, add a JSON configuration in `configs/models/`.
Choose `openai-chat`, `openai-responses`, `anthropic`, or `google`, set the actual served
model name, and name the environment variables containing its key and optional endpoint.
The same interface is used for subject models and judges; judge configurations live in
`configs/judges/`.

```json
{
  "backend": "openai-chat",
  "model": "your-served-model",
  "api_key_env": "G2V_API_KEY",
  "base_url_env": "G2V_BASE_URL",
  "temperature": 0,
  "max_tokens": 1024
}
```

## New Backends

1. Add a module to `graph2vision/models/` and subclass `BaseModel`.
2. Implement `_generate(prompt, pictures, schema=None, system=None)`. Pictures are ordered
   `(MIME type, base64 content)` pairs. Preserve their order and the question text.
3. Return a `ModelResponse` containing text, the model version reported by the service,
   and its completion status. Keep API SDK imports lazy.
4. Register the class in `MODEL_BACKENDS` in `graph2vision/models/__init__.py`.
5. Add a configuration and a request-payload test without live credentials.

`BaseModel.complete()` rejects empty and truncated responses. The execution layer binds
results to sample IDs, image hashes and model settings, and keeps failed requests separate
from model answers. Evaluation validates the judge's three integer scores independently
of the provider SDK.

Use `tests/test_providers.py` as an example for testing image ordering, structured output,
model-version metadata and credential handling.
