from types import SimpleNamespace

import pytest

from graph2vision.models import load_model
from graph2vision.models.base import image_payload


def test_compatible_payload_keeps_all_images_and_schema(samples, monkeypatch):
    rows, root = samples
    monkeypatch.setenv("TEST_PROVIDER_KEY", "synthetic-credential")
    monkeypatch.setenv("TEST_PROVIDER_URL", "https://example.invalid/v1")
    provider = load_model({"backend": "openai-chat", "model": "toy", "api_key_env": "TEST_PROVIDER_KEY",
                         "base_url_env": "TEST_PROVIDER_URL", "temperature": 0, "image_first": False,
                         "extra_body": {"chat_template_kwargs": {"enable_thinking": False}}})
    captured = {}

    def create(**kwargs):
        captured.update(kwargs)
        return SimpleNamespace(model="toy-version", choices=[SimpleNamespace(
            message=SimpleNamespace(content='{"gpa":3,"ira":3,"rcc":3}'), finish_reason="stop")])

    provider.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    schema = {"type": "object"}
    response = provider.complete("Q", [root / p for p in rows[0]["images"]], schema=schema, system="S")
    assert response.model == "toy-version"
    assert captured["messages"][0]["content"] == "S"
    content = captured["messages"][1]["content"]
    assert content[0]["text"] == "Q" and len(content) == 4
    assert all(p["image_url"]["url"].startswith("data:image/png;base64,") for p in content[1:])
    assert captured["response_format"]["json_schema"]["schema"] == schema
    assert "synthetic-credential" not in str(provider.public_config)
    assert "example.invalid" not in str(provider.public_config)


def test_truncation_not_treated_as_success(monkeypatch):
    monkeypatch.setenv("TEST_PROVIDER_KEY", "synthetic-credential")
    provider = load_model({"backend": "anthropic", "model": "toy", "api_key_env": "TEST_PROVIDER_KEY"})
    provider.client = SimpleNamespace(messages=SimpleNamespace(create=lambda **kwargs: SimpleNamespace(
        model="toy", stop_reason="max_tokens", content=[SimpleNamespace(type="text", text="partial")]
    )))
    with pytest.raises(RuntimeError, match="finish normally"):
        provider.complete("Q", [])


def test_magic_bytes_not_extension(samples):
    rows, root = samples
    wrong_name = root / "png_mislabeled.jpg"
    wrong_name.write_bytes((root / rows[0]["images"][0]).read_bytes())
    assert image_payload(wrong_name)[0] == "image/png"
    assert wrong_name.exists()


def test_credentials_must_be_explicit(monkeypatch):
    monkeypatch.delenv("ABSENT_PROVIDER_KEY", raising=False)
    with pytest.raises(ValueError, match="unset"):
        load_model({"backend": "openai-chat", "model": "toy", "api_key_env": "ABSENT_PROVIDER_KEY"})
    with pytest.raises(ValueError, match="Unknown provider fields"):
        load_model({"backend": "openai-chat", "model": "toy", "api_key": "never-inline"})


def test_responses_backend_passes_original_images_and_rubric(samples, monkeypatch):
    rows, root = samples
    monkeypatch.setenv("TEST_PROVIDER_KEY", "synthetic-credential")
    model = load_model({"backend": "openai-responses", "model": "toy", "api_key_env": "TEST_PROVIDER_KEY",
                        "image_first": False, "max_tokens": 64})
    captured = {}

    def create(**kwargs):
        captured.update(kwargs)
        return SimpleNamespace(output_text="answer", model="toy-version", status="completed")

    model.client = SimpleNamespace(responses=SimpleNamespace(create=create))
    response = model.complete("rubric", [root / p for p in rows[0]["images"]],
                              schema={"type": "object"}, system="system")
    assert response.model == "toy-version"
    assert captured["input"][0]["content"][0]["text"] == "rubric"
    assert len(captured["input"][0]["content"]) == 4
    assert captured["instructions"] == "system" and captured["max_output_tokens"] == 64


def test_gemini_backend_preserves_images_and_model_version(samples, monkeypatch):
    import sys
    from types import ModuleType
    rows, root = samples
    monkeypatch.setenv("TEST_PROVIDER_KEY", "synthetic-credential")
    sdk, google = ModuleType("google.genai"), ModuleType("google")
    sdk.types = SimpleNamespace(Part=SimpleNamespace(
        from_text=lambda **kwargs: kwargs, from_bytes=lambda **kwargs: kwargs))
    google.genai = sdk
    monkeypatch.setitem(sys.modules, "google", google)
    monkeypatch.setitem(sys.modules, "google.genai", sdk)
    captured = {}

    def generate_content(**kwargs):
        captured.update(kwargs)
        return SimpleNamespace(text="answer", model_version="gemini-version",
                               candidates=[SimpleNamespace(finish_reason=SimpleNamespace(name="STOP"))])

    model = load_model({"backend": "google", "model": "gemini", "api_key_env": "TEST_PROVIDER_KEY"})
    model.client = SimpleNamespace(models=SimpleNamespace(generate_content=generate_content))
    response = model.complete("question", [root / p for p in rows[0]["images"]], schema={"type": "object"})
    assert response.model == "gemini-version"
    assert len(captured["contents"]) == 4
    assert captured["contents"][-1]["text"] == "question"
    assert captured["config"]["response_json_schema"] == {"type": "object"}
