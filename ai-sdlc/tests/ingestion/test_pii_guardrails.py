"""Tests for pii_guardrails module."""

import json
import sys
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from conftest import make_chat_response
from models import PIIMaskingResult, PIIType
from pii_guardrails import _map_entity_type, _parse_llm_response, create_mock_masking_result, mask_pii
from prompt_loader import load_prompt


class TestParseLLMResponse:
    def test_valid_json(self):
        raw = json.dumps({"masked_markdown": "Hello [EMAIL]", "entities": [
            {"entity_type": "EMAIL", "original_text": "a@b.com", "replacement": "[EMAIL]"}
        ]})
        result = _parse_llm_response(raw)
        assert result["masked_markdown"] == "Hello [EMAIL]"

    def test_json_with_fencing(self):
        raw = '```json\n{"masked_markdown": "test", "entities": []}\n```'
        assert _parse_llm_response(raw)["masked_markdown"] == "test"

    def test_invalid_json_returns_raw(self):
        raw = "This is not JSON"
        assert _parse_llm_response(raw)["masked_markdown"] == raw

    def test_embedded_json(self):
        raw = 'Here: {"masked_markdown": "clean", "entities": []} done'
        assert _parse_llm_response(raw)["masked_markdown"] == "clean"


class TestMapEntityType:
    def test_known_types(self):
        assert _map_entity_type("EMAIL") == PIIType.EMAIL
        assert _map_entity_type("PHONE") == PIIType.PHONE
        assert _map_entity_type("PERSON") == PIIType.PERSON

    def test_case_insensitive(self):
        assert _map_entity_type("email") == PIIType.EMAIL

    def test_unknown(self):
        assert _map_entity_type("FOOBAR") == PIIType.OTHER


class TestMockResult:
    def test_creates_valid(self):
        r = create_mock_masking_result()
        assert "[EMAIL]" in r.masked_markdown
        assert r.entity_count == 2
        assert r.entity_type_counts["EMAIL"] == 1


@pytest.mark.asyncio
class TestMaskPII:
    async def test_empty_markdown(self, mock_openai_client):
        r = await mask_pii("", mock_openai_client)
        assert r.masked_markdown == "" and r.entity_count == 0

    async def test_calls_llm(self, mock_openai_client):
        resp = json.dumps({"masked_markdown": "[EMAIL] hi", "entities": [
            {"entity_type": "EMAIL", "original_text": "x@y.com", "replacement": "[EMAIL]"}
        ]})
        mock_openai_client.chat.completions.create = AsyncMock(
            return_value=make_chat_response(resp)
        )
        r = await mask_pii("x@y.com hi", mock_openai_client)
        assert "[EMAIL]" in r.masked_markdown and r.entity_count == 1


class TestPromptLoading:
    def test_loads(self):
        p = load_prompt("pii_masking", Path(__file__).parent.parent / "prompts")
        assert p.version == "v1" and "{{content}}" in p.user_template

    def test_renders(self):
        p = load_prompt("pii_masking", Path(__file__).parent.parent / "prompts")
        rendered = p.render_user(content="Hello world")
        assert "Hello world" in rendered and "{{" not in rendered
