"""Tests for extractor module."""

import json
import sys
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from conftest import VALID_PROCESS_JSON, BROKEN_DUPLICATE_IDS_JSON, BROKEN_SEQUENCE_JSON, make_chat_response
from extractor import (
    ExtractionError, _parse_extraction_response,
    create_mock_extraction_result, extract_process_model, validate_json_fast_path,
)
from ingestion.models import ProcessModel


class TestParseExtractionResponse:
    def test_valid(self):
        assert _parse_extraction_response(json.dumps({"process_name": "T"}))["process_name"] == "T"

    def test_fenced(self):
        assert _parse_extraction_response('```json\n{"a": 1}\n```')["a"] == 1

    def test_invalid(self):
        assert _parse_extraction_response("not json") is None

    def test_non_dict(self):
        assert _parse_extraction_response("[1,2,3]") is None


class TestJsonFastPath:
    def test_valid(self, valid_process_json_file):
        m = validate_json_fast_path(str(valid_process_json_file))
        assert isinstance(m, ProcessModel)
        assert m.process_name == "Invoice Approval Process"
        assert m.step_count == 4 and m.actor_count == 3

    def test_file_not_found(self):
        with pytest.raises(ExtractionError, match="not found"):
            validate_json_fast_path("/nonexistent/file.json")

    def test_invalid_json_syntax(self, tmp_path):
        f = tmp_path / "bad.json"; f.write_text("{not valid")
        with pytest.raises(ExtractionError, match="Invalid JSON"):
            validate_json_fast_path(str(f))

    def test_schema_fails(self, broken_schema_json_file):
        with pytest.raises(ExtractionError, match="validation failed"):
            validate_json_fast_path(str(broken_schema_json_file))

    def test_duplicate_ids(self, tmp_path):
        f = tmp_path / "d.json"; f.write_text(json.dumps(BROKEN_DUPLICATE_IDS_JSON))
        with pytest.raises(ExtractionError, match="validation failed"):
            validate_json_fast_path(str(f))

    def test_bad_sequence(self, tmp_path):
        f = tmp_path / "s.json"; f.write_text(json.dumps(BROKEN_SEQUENCE_JSON))
        with pytest.raises(ExtractionError, match="validation failed"):
            validate_json_fast_path(str(f))


@pytest.mark.asyncio
class TestExtractProcessModel:
    async def test_success(self):
        client = AsyncMock()
        client.chat.completions.create = AsyncMock(
            return_value=make_chat_response(json.dumps(VALID_PROCESS_JSON))
        )
        r = await extract_process_model("# Test", "No flowcharts.", client, "test.docx")
        assert isinstance(r.process_model, ProcessModel) and r.attempts == 1

    async def test_retries_on_invalid(self):
        client = AsyncMock()
        client.chat.completions.create = AsyncMock(side_effect=[
            make_chat_response("not json"),
            make_chat_response(json.dumps(VALID_PROCESS_JSON)),
        ])
        r = await extract_process_model("# Test", "None", client)
        assert r.attempts == 2 and len(r.validation_errors) > 0

    async def test_fails_after_max_retries(self):
        client = AsyncMock()
        client.chat.completions.create = AsyncMock(
            return_value=make_chat_response("always invalid")
        )
        with pytest.raises(ExtractionError, match="Failed"):
            await extract_process_model("# Test", "None", client)
        assert client.chat.completions.create.call_count == 3


class TestProcessModelValidation:
    def test_valid(self):
        m = ProcessModel.model_validate(VALID_PROCESS_JSON)
        assert m.step_count == 4

    def test_empty_steps(self):
        from pydantic import ValidationError
        with pytest.raises(ValidationError):
            ProcessModel.model_validate({**VALID_PROCESS_JSON, "steps": []})

    def test_duplicate_ids(self):
        from pydantic import ValidationError
        data = {**VALID_PROCESS_JSON, "steps": [
            {"step_id": "S1", "sequence": 1, "name": "A", "actor_id": "ACT-001"},
            {"step_id": "S1", "sequence": 2, "name": "B", "actor_id": "ACT-001"},
        ]}
        with pytest.raises(ValidationError, match="Duplicate"):
            ProcessModel.model_validate(data)

    def test_decision_steps_property(self):
        m = ProcessModel.model_validate(VALID_PROCESS_JSON)
        assert len(m.decision_steps) == 1 and m.decision_steps[0].step_id == "STEP-002"
