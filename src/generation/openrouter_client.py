from typing import Any

from src.common.config import env, load_yaml
from src.common.logging import get_logger

log = get_logger(__name__)


class OpenRouterClient:
    def __init__(
        self,
        openai_client: Any | None = None,
        primary: str | None = None,
        fallbacks: list[str] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ):
        cfg = load_yaml("llm.yaml")
        self.primary = primary or cfg["primary"]["model"]
        self.fallbacks = fallbacks if fallbacks is not None else list(cfg.get("fallbacks", []))
        self.temperature = cfg["temperature"] if temperature is None else temperature
        self.max_tokens = cfg["max_tokens"] if max_tokens is None else max_tokens
        self.client = openai_client or self._build_client()

    def _build_client(self):
        from openai import OpenAI
        return OpenAI(
            api_key=env("OPENROUTER_API_KEY"),
            base_url=env("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"),
            default_headers={
                "HTTP-Referer": env("OPENROUTER_HTTP_REFERER", "http://localhost"),
                "X-Title": env("OPENROUTER_X_TITLE", "assignment-colpali"),
            },
        )

    def complete(self, messages: list[dict[str, Any]]) -> str:
        candidates = [self.primary, *self.fallbacks]
        last_err: Exception | None = None
        for model in candidates:
            try:
                log.info("Calling OpenRouter with model=%s", model)
                resp = self.client.chat.completions.create(
                    model=model,
                    messages=messages,
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                )
                return resp.choices[0].message.content or ""
            except Exception as e:
                log.warning("Model %s failed: %s", model, e)
                last_err = e
        raise RuntimeError(f"All OpenRouter models failed: {last_err}")
