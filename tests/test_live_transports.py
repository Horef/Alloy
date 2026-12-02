"""Opt-in live smoke tests: one tiny structured call per model transport (`pytest -m live`).

Skipped unless `-m live` is given (see `conftest.py`), so the default run, `-m ''` and CI never make a
paid call. Each test also skips cleanly when its environment variables are missing. A passing run
shows that the transport authenticates, returns schema-valid output and logs what it should; it does
not show output quality. Variables per transport:

- `direct`: `GEMINI_API_KEY`, `ALLOY_LIVE_GEMINI_MODEL`
- `apigee`: `APIGEE_API_KEY`, `ALLOY_LIVE_APIGEE_BASE_URL`, `ALLOY_LIVE_GEMINI_MODEL`
- `openai`: `OPENAI_API_KEY`, `ALLOY_LIVE_OPENAI_BASE_URL`, `ALLOY_LIVE_OPENAI_MODEL`
- `bedrock`: `ALLOY_LIVE_BEDROCK_MODEL`, optional `ALLOY_LIVE_BEDROCK_REGION` and `ALLOY_LIVE_BEDROCK_PROFILE`,
  the optional `boto3` package and AWS credentials from the standard chain

Only the Gemini client logs quota headers (`gemini_quota`, sent by the Apigee gateway); the other
transports have no quota logging, so they check that no retry or failure was logged instead.
"""
import logging
import os

import pytest
from pydantic import BaseModel

from chatbot_eval.llm import GeminiStructuredLLM
from chatbot_eval.llm_providers import BedrockStructuredLLM, OpenAICompatibleLLM

pytestmark = pytest.mark.live

PROMPT = "What is the capital of France? Answer with the city name only, in English."


class Capital(BaseModel):
    capital: str


def _env(*names: str) -> list[str]:
    missing = [name for name in names if not os.getenv(name)]
    if missing:
        pytest.skip(f"set {', '.join(missing)} to run this live test")
    return [os.environ[name] for name in names]


def _assert_valid_answer(result, caplog, *, expect_quota: bool) -> None:
    assert isinstance(result, Capital)
    assert "paris" in result.capital.lower()
    messages = [record.getMessage() for record in caplog.records]
    assert not [m for m in messages if "call_retry" in m or "call_failed" in m], messages
    if expect_quota:
        assert any(m.startswith("gemini_quota ") for m in messages), "the gateway sent no quota headers"


def test_gemini_direct_returns_schema_valid_output(caplog):
    key, model = _env("GEMINI_API_KEY", "ALLOY_LIVE_GEMINI_MODEL")
    caplog.set_level(logging.INFO)
    client = GeminiStructuredLLM(key, 1, transport="direct", request_timeout_seconds=60)
    _assert_valid_answer(client.generate(PROMPT, Capital, model), caplog, expect_quota=False)


def test_gemini_through_apigee_returns_schema_valid_output_and_logs_quota(caplog):
    key, base_url, model = _env("APIGEE_API_KEY", "ALLOY_LIVE_APIGEE_BASE_URL", "ALLOY_LIVE_GEMINI_MODEL")
    caplog.set_level(logging.INFO)
    client = GeminiStructuredLLM(
        "", 1, transport="apigee", apigee_api_key=key, apigee_base_url=base_url, request_timeout_seconds=60,
    )
    _assert_valid_answer(client.generate(PROMPT, Capital, model), caplog, expect_quota=True)


def test_openai_compatible_returns_schema_valid_output(caplog):
    key, base_url, model = _env("OPENAI_API_KEY", "ALLOY_LIVE_OPENAI_BASE_URL", "ALLOY_LIVE_OPENAI_MODEL")
    caplog.set_level(logging.INFO)
    client = OpenAICompatibleLLM(base_url, key, max_retries=1, request_timeout_seconds=60)
    _assert_valid_answer(client.generate(PROMPT, Capital, model), caplog, expect_quota=False)


def test_bedrock_returns_schema_valid_output(caplog):
    (model,) = _env("ALLOY_LIVE_BEDROCK_MODEL")
    pytest.importorskip("boto3", reason="install the bedrock extra to run this live test")
    caplog.set_level(logging.INFO)
    client = BedrockStructuredLLM(
        os.getenv("ALLOY_LIVE_BEDROCK_REGION", ""), os.getenv("ALLOY_LIVE_BEDROCK_PROFILE", ""),
        max_retries=1, request_timeout_seconds=60,
    )
    _assert_valid_answer(client.generate(PROMPT, Capital, model), caplog, expect_quota=False)
