"""Tests for image_classifier module."""

import json
import sys
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from conftest import make_chat_response
from image_classifier import (
    _map_image_type, _parse_classification_response,
    classify_image, create_mock_classification, filter_allowed_images,
)
from ..ingestion.models import ImageClassificationResult, ImageMeta, ImageType, can_send_to_llm


class TestCanSendToLLM:
    def test_allowed(self):
        assert can_send_to_llm(ImageType.FLOWCHART)
        assert can_send_to_llm(ImageType.ARCHITECTURE_DIAGRAM)
        assert can_send_to_llm(ImageType.SEQUENCE_DIAGRAM)

    def test_blocked(self):
        assert not can_send_to_llm(ImageType.SCREENSHOT)
        assert not can_send_to_llm(ImageType.LOGO)
        assert not can_send_to_llm(ImageType.UNKNOWN)
        assert not can_send_to_llm(ImageType.OTHER)


class TestMapImageType:
    def test_known(self):
        assert _map_image_type("FLOWCHART") == ImageType.FLOWCHART
        assert _map_image_type("SCREENSHOT") == ImageType.SCREENSHOT

    def test_unknown(self):
        assert _map_image_type("FOOBAR") == ImageType.UNKNOWN


class TestParseClassification:
    def test_valid(self):
        r = _parse_classification_response(json.dumps(
            {"image_type": "FLOWCHART", "confidence": 0.95, "reasoning": "arrows"}
        ))
        assert r["image_type"] == "FLOWCHART"

    def test_invalid(self):
        r = _parse_classification_response("not json")
        assert r["image_type"] == "UNKNOWN"


class TestFilterAllowed:
    def test_splits_correctly(self):
        m1 = ImageMeta(image_id="IMG-1", page_number=1, image_type=ImageType.FLOWCHART)
        m2 = ImageMeta(image_id="IMG-2", page_number=2, image_type=ImageType.SCREENSHOT)
        m3 = ImageMeta(image_id="IMG-3", page_number=3, image_type=ImageType.ARCHITECTURE_DIAGRAM)
        cs = [
            ImageClassificationResult(image_id="IMG-1", image_type=ImageType.FLOWCHART, confidence=0.9),
            ImageClassificationResult(image_id="IMG-2", image_type=ImageType.SCREENSHOT, confidence=0.85),
            ImageClassificationResult(image_id="IMG-3", image_type=ImageType.ARCHITECTURE_DIAGRAM, confidence=0.8),
        ]
        allowed, blocked = filter_allowed_images(cs, [m1, m2, m3])
        assert len(allowed) == 2 and len(blocked) == 1
        assert blocked[0].image_id == "IMG-2"

    def test_all_blocked(self):
        m = ImageMeta(image_id="IMG-1", page_number=1)
        cs = [ImageClassificationResult(image_id="IMG-1", image_type=ImageType.SCREENSHOT, confidence=0.9)]
        allowed, blocked = filter_allowed_images(cs, [m])
        assert len(allowed) == 0 and len(blocked) == 1


@pytest.mark.asyncio
class TestClassifyImage:
    async def test_calls_llm(self):
        client = AsyncMock()
        client.chat.completions.create = AsyncMock(return_value=make_chat_response(
            json.dumps({"image_type": "FLOWCHART", "confidence": 0.93, "reasoning": "arrows"})
        ))
        meta = ImageMeta(image_id="IMG-T1", page_number=1, caption="Flow")
        r = await classify_image("dGVzdA==", meta, client)
        assert r.image_type == ImageType.FLOWCHART and r.confidence == 0.93
