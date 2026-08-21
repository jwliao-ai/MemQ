from types import SimpleNamespace

import pytest

from mrl_tg.providers.base import (
    API_MAX_RETRIES,
    API_RETRY_DELAYS,
    get_retry_delay,
    is_retryable_api_error,
)


def test_api_retry_policy_is_single_layer_with_eight_thirty_second_attempts():
    assert API_MAX_RETRIES == 8
    assert API_RETRY_DELAYS == (30.0,) * 8
    assert [get_retry_delay(attempt) for attempt in range(1, 10)] == [30.0] * 9


def test_api_retry_policy_honors_retry_after():
    error = RuntimeError("rate limited")
    error.response = SimpleNamespace(headers={"Retry-After": "90"})
    assert get_retry_delay(1, error) == pytest.approx(90.0)


def test_openai_provider_disables_sdk_retries(monkeypatch, tmp_path):
    captured = {}

    def fake_openai(**kwargs):
        captured.update(kwargs)
        return object()

    monkeypatch.setattr("mrl_tg.providers.llm.OpenAI", fake_openai)
    from mrl_tg.providers.llm import OpenAILLM

    OpenAILLM(
        api_key="test-key",
        model="test-model",
        token_log_dir=str(tmp_path),
    )
    assert captured["max_retries"] == 0


def test_embedding_provider_disables_sdk_retries(monkeypatch, tmp_path):
    captured = {}

    def fake_openai(**kwargs):
        captured.update(kwargs)
        return object()

    monkeypatch.setattr("mrl_tg.providers.embedding.OpenAI", fake_openai)
    from mrl_tg.providers.embedding import OpenAIEmbedder

    OpenAIEmbedder(
        api_key="test-key",
        model="test-embedding-model",
        token_log_dir=str(tmp_path),
    )
    assert captured["max_retries"] == 0


def test_nginx_html_405_is_retryable_but_plain_405_is_not():
    class GatewayError(Exception):
        def __init__(self, message):
            super().__init__(message)
            self.response = SimpleNamespace(status_code=405)

    assert is_retryable_api_error(
        GatewayError("<html><center>405 Not Allowed</center><hr>nginx</html>")
    )
    assert not is_retryable_api_error(GatewayError("405 method not allowed"))
