"""
Flowchart Describer — LLM vision-based flowchart description.

Takes images classified as flowcharts/diagrams and sends them to
GPT-4o vision to extract structured descriptions.
Only processes images that passed the image classifier gate.
"""

from __future__ import annotations

import json
import re
from typing import Any

from models import FlowchartDescriptionResult, ImageMeta, can_send_to_llm
from prompt_loader import PromptTemplate, load_prompt


async def describe_flowchart(
    image_b64: str,
    image_meta: ImageMeta,
    client: Any,  # AsyncAzureOpenAI
    prompt: PromptTemplate | None = None,
    mime_type: str = "image/png",
) -> FlowchartDescriptionResult:
    """
    Generate a structured description of a flowchart image.

    Raises:
        ValueError: If image type is not allowed for LLM processing
    """
    if not can_send_to_llm(image_meta.image_type):
        raise ValueError(
            f"Image {image_meta.image_id} has type {image_meta.image_type.value} "
            f"which is not allowed for LLM processing"
        )

    if prompt is None:
        prompt = load_prompt("flowchart_description")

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
    parsed = _parse_description_response(raw_content)

    result = FlowchartDescriptionResult(
        image_id=image_meta.image_id,
        description=parsed.get("description", ""),
        actors_found=parsed.get("actors", []),
        steps_found=[s.get("label", "") for s in parsed.get("steps", [])],
        decisions_found=[d.get("condition", "") for d in parsed.get("decisions", [])],
        confidence=float(parsed.get("confidence", 0.0)),
    )

    image_meta.flowchart_description = result.description
    return result


async def describe_all_flowcharts(
    allowed_images: list[ImageMeta],
    images_b64: dict[str, str],
    client: Any,
    prompt: PromptTemplate | None = None,
) -> list[FlowchartDescriptionResult]:
    """Describe all allowed flowchart/diagram images."""
    results: list[FlowchartDescriptionResult] = []

    for meta in allowed_images:
        b64 = images_b64.get(meta.image_id)
        if b64 is None:
            results.append(FlowchartDescriptionResult(
                image_id=meta.image_id,
                description="[Image bytes not available]",
                confidence=0.0,
            ))
            continue

        result = await describe_flowchart(
            image_b64=b64, image_meta=meta,
            client=client, prompt=prompt, mime_type=meta.mime_type,
        )
        results.append(result)

    return results


def format_descriptions_for_extraction(
    descriptions: list[FlowchartDescriptionResult],
) -> str:
    """Format flowchart descriptions for injection into the extraction prompt."""
    if not descriptions:
        return "No flowchart diagrams were found in this document."

    parts: list[str] = []
    for desc in descriptions:
        section = f"--- Flowchart: {desc.image_id} ---\n"
        section += f"Description: {desc.description}\n"
        if desc.actors_found:
            section += f"Actors: {', '.join(desc.actors_found)}\n"
        if desc.steps_found:
            section += f"Steps: {', '.join(desc.steps_found)}\n"
        if desc.decisions_found:
            section += f"Decisions: {', '.join(desc.decisions_found)}\n"
        section += f"Confidence: {desc.confidence:.2f}\n"
        parts.append(section)

    return "\n".join(parts)


def _parse_description_response(raw: str) -> dict:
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
        return {"description": raw, "confidence": 0.3}


# ── Test helpers ──────────────────────────────────────────────────

def create_mock_description(image_id: str = "IMG-000001") -> FlowchartDescriptionResult:
    return FlowchartDescriptionResult(
        image_id=image_id,
        description="Process starts with user submitting a request. "
                    "Manager reviews and either approves or rejects.",
        actors_found=["User", "Manager", "System"],
        steps_found=["Submit Request", "Review", "Approve", "Reject", "Process"],
        decisions_found=["Is request valid?", "Approved?"],
        confidence=0.85,
    )
