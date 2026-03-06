"""Tests for flowchart_describer module."""

import json
import sys
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from conftest import make_chat_response
from flowchart_describer import (
    _parse_description_response, create_mock_description,
    describe_flowchart, format_descriptions_for_extraction,
)
from ..ingestion.models import FlowchartDescriptionResult, ImageMeta, ImageType


class TestParseDescription:
    def test_valid(self):
        r = _parse_description_response(json.dumps(
            {"description": "A flow", "actors": ["User"], "confidence": 0.88}
        ))
        assert r["description"] == "A flow"

    def test_invalid(self):
        r = _parse_description_response("not json")
        assert "description" in r


class TestFormatDescriptions:
    def test_no_descriptions(self):
        assert "No flowchart" in format_descriptions_for_extraction([])

    def test_single(self):
        d = FlowchartDescriptionResult(
            image_id="IMG-001", description="Approval flow",
            actors_found=["User", "Manager"], steps_found=["Submit", "Review"],
            decisions_found=["Valid?"], confidence=0.85,
        )
        text = format_descriptions_for_extraction([d])
        assert "IMG-001" in text and "Approval flow" in text and "User" in text

    def test_multiple(self):
        ds = [FlowchartDescriptionResult(image_id=f"IMG-{i}", description=f"Flow {i}", confidence=0.8) for i in range(3)]
        text = format_descriptions_for_extraction(ds)
        assert "IMG-0" in text and "IMG-1" in text and "IMG-2" in text


@pytest.mark.asyncio
class TestDescribeFlowchart:
    async def test_gate_blocks_screenshot(self):
        meta = ImageMeta(image_id="IMG-1", page_number=1, image_type=ImageType.SCREENSHOT)
        with pytest.raises(ValueError, match="not allowed"):
            await describe_flowchart("dGVzdA==", meta, AsyncMock())

    async def test_gate_blocks_unknown(self):
        meta = ImageMeta(image_id="IMG-1", page_number=1, image_type=ImageType.UNKNOWN)
        with pytest.raises(ValueError, match="not allowed"):
            await describe_flowchart("dGVzdA==", meta, AsyncMock())

    async def test_allows_flowchart(self):
        client = AsyncMock()
        client.chat.completions.create = AsyncMock(return_value=make_chat_response(
            json.dumps({"description": "Simple flow", "actors": ["User"],
                        "steps": [{"label": "Start", "type": "start", "sequence": 1}],
                        "decisions": [], "confidence": 0.9})
        ))
        meta = ImageMeta(image_id="IMG-1", page_number=1, image_type=ImageType.FLOWCHART)
        r = await describe_flowchart("dGVzdA==", meta, client)
        assert r.description == "Simple flow" and meta.flowchart_description == "Simple flow"
