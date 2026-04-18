from unittest.mock import MagicMock

import pytest

from src.generation.openrouter_client import OpenRouterClient


def test_client_uses_primary_when_available():
    fake_openai = MagicMock()
    resp = MagicMock()
    resp.choices = [MagicMock(message=MagicMock(content="hello"))]
    fake_openai.chat.completions.create.return_value = resp

    client = OpenRouterClient(openai_client=fake_openai,
                              primary="primary/model",
                              fallbacks=["fb/1"])
    out = client.complete([{"role": "user", "content": "hi"}])
    assert out == "hello"
    fake_openai.chat.completions.create.assert_called_once()
    kwargs = fake_openai.chat.completions.create.call_args.kwargs
    assert kwargs["model"] == "primary/model"


def test_client_falls_back_on_primary_error():
    fake = MagicMock()
    good = MagicMock()
    good.choices = [MagicMock(message=MagicMock(content="fallback answer"))]
    fake.chat.completions.create.side_effect = [RuntimeError("rate limit"), good]

    client = OpenRouterClient(openai_client=fake, primary="p/m", fallbacks=["fb/1"])
    out = client.complete([{"role": "user", "content": "hi"}])
    assert out == "fallback answer"
    assert fake.chat.completions.create.call_count == 2
