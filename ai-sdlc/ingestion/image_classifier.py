"""
Image Classifier — LLM vision-based image type classification.

Classifies each extracted image as flowchart, screenshot, architecture
diagram, etc. Only allowed types proceed to flowchart description.
"""

from __future__ import annotations

import json
import re
from typing import Any

from models import (
    IMAGES_ALLOWED_FOR_LLM,
    ImageClassificationResult,
    ImageMeta,
    ImageType,
    can_send_to_llm,
)
from prompt_loader import PromptTemplate, load_prompt


async def classify_image(
    image_b64: str,
    image_meta: ImageMeta,
    client: Any,  # AsyncAzureOpenAI
    prompt: PromptTemplate | None = None,
    mime_type: str = "image/png",
) -> ImageClassificationResult:
    """Classify a single image using LLM vision."""
    if prompt is None:
        prompt = load_prompt("image_classification")

    messages = prompt.to_messages_with_image(
        image_b64=image_b64,
        mime_type=mime_type,
        page_number=str(image_meta.page_number),
        caption=image_meta.caption or "none",
        surrounding_text=image_meta.surrounding_text[:500] or "none",
    )

    response = await client.chat.completions.create(
        model=prompt.model,
        messages=messages,
        temperature=prompt.temperature,
        max_tokens=prompt.max_tokens,
    )

    raw_content = response.choices[0].message.content or "{}"
    parsed = _parse_classification_response(raw_content)

    return ImageClassificationResult(
        image_id=image_meta.image_id,
        image_type=_map_image_type(parsed.get("image_type", "UNKNOWN")),
        confidence=float(parsed.get("confidence", 0.3)),
        reasoning=parsed.get("reasoning", ""),
    )


async def classify_all_images(
    images_b64: dict[str, str],
    images_meta: list[ImageMeta],
    client: Any,
    prompt: PromptTemplate | None = None,
) -> list[ImageClassificationResult]:
    """Classify all extracted images. Updates image_meta in-place."""
    results: list[ImageClassificationResult] = []

    for meta in images_meta:
        b64 = images_b64.get(meta.image_id)
        if b64 is None:
            result = ImageClassificationResult(
                image_id=meta.image_id,
                image_type=ImageType.UNKNOWN,
                confidence=0.0,
                reasoning="No image bytes available for classification",
            )
        else:
            result = await classify_image(
                image_b64=b64, image_meta=meta,
                client=client, prompt=prompt, mime_type=meta.mime_type,
            )

        meta.image_type = result.image_type
        meta.image_type_confidence = result.confidence
        results.append(result)

    return results


def filter_allowed_images(
    classifications: list[ImageClassificationResult],
    images_meta: list[ImageMeta],
) -> tuple[list[ImageMeta], list[ImageMeta]]:
    """Split images into allowed (for flowchart description) and blocked."""
    allowed: list[ImageMeta] = []
    blocked: list[ImageMeta] = []
    class_map = {c.image_id: c for c in classifications}

    for meta in images_meta:
        classification = class_map.get(meta.image_id)
        if classification and can_send_to_llm(classification.image_type):
            allowed.append(meta)
        else:
            blocked.append(meta)

    return allowed, blocked


def _parse_classification_response(raw: str) -> dict:
    cleaned = raw.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if match:
            try:
                return json.loads(match.group())
            except json.JSONDecodeError:
                pass
        return {"image_type": "UNKNOWN", "confidence": 0.3, "reasoning": "Parse failed"}


def _map_image_type(raw_type: str) -> ImageType:
    mapping = {
        "FLOWCHART": ImageType.FLOWCHART,
        "SCREENSHOT": ImageType.SCREENSHOT,
        "ARCHITECTURE_DIAGRAM": ImageType.ARCHITECTURE_DIAGRAM,
        "SEQUENCE_DIAGRAM": ImageType.SEQUENCE_DIAGRAM,
        "TABLE_IMAGE": ImageType.TABLE_IMAGE,
        "LOGO": ImageType.LOGO,
        "OTHER": ImageType.OTHER,
    }
    return mapping.get(raw_type.upper(), ImageType.UNKNOWN)


# ── Test helpers ──────────────────────────────────────────────────

def create_mock_classification(
    image_id: str = "IMG-000001",
    image_type: ImageType = ImageType.FLOWCHART,
    confidence: float = 0.92,
) -> ImageClassificationResult:
    return ImageClassificationResult(
        image_id=image_id, image_type=image_type,
        confidence=confidence, reasoning="Mock classification",
    )
