"""Tests for pipeline orchestrator."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from conftest import VALID_PROCESS_JSON
from models import FileFormat, PipelineResult
from pipeline import PipelineConfig, PipelineContext, run_pipeline, save_result


class TestPipelineConfig:
    def test_defaults(self):
        c = PipelineConfig()
        assert c.doc_intelligence_endpoint == "" and c.output_dir == "./output"


class TestPipelineContext:
    def test_initial_state(self):
        ctx = PipelineContext()
        assert ctx.llm_calls == 0 and ctx.process_model is None


@pytest.mark.asyncio
class TestJsonFastPath:
    async def test_works(self, valid_process_json_file):
        r = await run_pipeline(str(valid_process_json_file), PipelineConfig())
        assert isinstance(r, PipelineResult)
        assert r.is_json_fast_path and r.file_format == FileFormat.JSON
        assert r.process_model.step_count == 4 and r.total_llm_calls == 0

    async def test_invalid_fails(self, broken_schema_json_file):
        with pytest.raises(Exception):
            await run_pipeline(str(broken_schema_json_file), PipelineConfig())


class TestSaveResult:
    def test_saves_files(self, tmp_path):
        from extractor import create_mock_extraction_result
        ext = create_mock_extraction_result()
        result = PipelineResult(
            process_model=ext.process_model, source_file="test.docx",
            file_format=FileFormat.DOCX, pii_entities_detected=3,
            total_llm_calls=5, duration_seconds=12.5,
        )
        out_path = save_result(result, str(tmp_path))
        assert out_path.exists() and out_path.suffix == ".json"

        with open(out_path) as f:
            data = json.load(f)
        assert data["process_name"] == "Invoice Approval Process" and len(data["steps"]) == 4

        meta_path = tmp_path / f"{result.process_model.process_id}_metadata.json"
        assert meta_path.exists()
        with open(meta_path) as f:
            meta = json.load(f)
        assert meta["pii_entities_detected"] == 3 and meta["total_llm_calls"] == 5
