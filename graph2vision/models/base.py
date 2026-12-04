"""Common interface for the vision-language model backends."""

from abc import ABC, abstractmethod
import base64
from dataclasses import dataclass
import os
from pathlib import Path
from urllib.parse import urlsplit

from PIL import Image

from graph2vision.utils.io import digest


@dataclass(frozen=True)
class ModelResponse:
    text: str
    model: str
    finish_reason: str


def image_payload(path):
    with Image.open(path) as img:
        fmt = img.format
        img.verify()
    mime = {"PNG": "image/png", "JPEG": "image/jpeg", "WEBP": "image/webp",
            "GIF": "image/gif"}.get(fmt)
    if mime is None:
        raise ValueError("Unsupported image format; convert explicitly before running")
    return mime, base64.b64encode(Path(path).read_bytes()).decode("ascii")


class BaseModel(ABC):
    """An ordered multi-image prompt in, a labelled model response out."""

    def __init__(self, config):
        allowed = {"backend", "model", "api_key_env", "base_url_env", "temperature",
                   "max_tokens", "timeout", "seed", "extra_body", "image_detail",
                   "max_retries", "system", "image_first"}
        if set(config) - allowed:
            raise ValueError("Unknown provider fields; use environment variables for credentials")
        self.config = dict(config)
        self.backend, self.model = config["backend"], config["model"]
        self.key = os.environ.get(config["api_key_env"])
        if not self.key:
            raise ValueError("Configured API key environment variable is unset")
        self.url = None
        if config.get("base_url_env"):
            self.url = os.environ.get(config["base_url_env"])
            if not self.url:
                raise ValueError("Configured base URL environment variable is unset")
            parsed = urlsplit(self.url)
            if parsed.scheme not in {"http", "https"} or not parsed.netloc or parsed.username is not None:
                raise ValueError("Invalid service URL")
        self.client = None

    @property
    def public_config(self):
        return {**self.config, "endpoint_sha256": digest(self.url or self.backend)}

    def client_options(self):
        options = {"api_key": self.key, "timeout": self.config.get("timeout", 180),
                   "max_retries": self.config.get("max_retries", 2)}
        if self.url:
            options["base_url"] = self.url
        return options

    def generation_options(self):
        options = {"model": self.model}
        if self.config.get("temperature") is not None:
            options["temperature"] = self.config["temperature"]
        return options

    def ordered_content(self, text, images):
        return images + [text] if self.config.get("image_first", True) else [text] + images

    def complete(self, prompt, images, *, schema=None, system=None):
        pictures = [image_payload(p) for p in images]
        response = self._generate(prompt, pictures, schema=schema,
                                  system=system if system is not None else self.config.get("system"))
        if response.finish_reason not in {"stop", "end_turn", "stop_sequence", "completed", "STOP"}:
            raise RuntimeError("Provider did not finish normally; output is not scoreable")
        if not response.text.strip():
            raise RuntimeError("Provider returned empty text")
        return response

    @abstractmethod
    def _generate(self, prompt, pictures, *, schema=None, system=None):
        """Return ModelResponse; pictures contains ordered (MIME type, base64) pairs."""
