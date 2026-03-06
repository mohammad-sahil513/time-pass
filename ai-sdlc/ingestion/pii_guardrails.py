"""
PII Guardrails — LLM-based PII detection and masking.

Uses Azure OpenAI to detect and mask PII in markdown text.
Prompts loaded from YAML templates.
"""

from __future__ import annotations

import json
import re
from typing import Any

from models import PIIEntity, PIIMaskingResult, PIIType
from prompt_loader import PromptTemplate, load_prompt


async def mask_pii(
    markdown: str,
    client: Any,  # AsyncAzureOpenAI
    prompt: PromptTemplate | None = None,
) -> PIIMaskingResult:
    """
    Detect and mask PII in markdown text using LLM.

    Args:
        markdown: Raw or placeholder-injected markdown text
        client: Azure OpenAI async client
        prompt: Optional override prompt template (for testing)

    Returns:
        PIIMaskingResult with masked text and entity list
    """
    if not markdown.strip():
        return PIIMaskingResult(masked_markdown=markdown)

    if prompt is None:
        prompt = load_prompt("pii_masking")

    messages = prompt.to_messages(content=markdown)

    response = await client.chat.completions.create(
        model=prompt.model,
        messages=messages,
        temperature=prompt.temperature,
        max_tokens=prompt.max_tokens,
    )

    raw_content = response.choices[0].message.content or "{}"
    parsed = _parse_llm_response(raw_content)

    entities: list[PIIEntity] = []
    for ent in parsed.get("entities", []):
        entity_type = _map_entity_type(ent.get("entity_type", "OTHER"))
        entities.append(PIIEntity(
            entity_type=entity_type,
            original_text=ent.get("original_text", ""),
            replacement=ent.get("replacement", f"[{entity_type.value}]"),
        ))

    return PIIMaskingResult(
        masked_markdown=parsed.get("masked_markdown", markdown),
        entities_found=entities,
    )


def _parse_llm_response(raw: str) -> dict:
    """Parse LLM JSON response, stripping markdown fences if present."""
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
        return {"masked_markdown": raw, "entities": []}


def _map_entity_type(raw_type: str) -> PIIType:
    """Map LLM-returned entity type string to PIIType enum."""
    mapping = {
        "EMAIL": PIIType.EMAIL,
        "PHONE": PIIType.PHONE,
        "PERSON": PIIType.PERSON,
        "IP_ADDRESS": PIIType.IP_ADDRESS,
        "CREDIT_CARD": PIIType.CREDIT_CARD,
        "SSN": PIIType.SSN,
        "URL": PIIType.URL,
        "ADDRESS": PIIType.ADDRESS,
        "DATE_OF_BIRTH": PIIType.DATE_OF_BIRTH,
    }
    return mapping.get(raw_type.upper(), PIIType.OTHER)


# ── Test helpers ──────────────────────────────────────────────────

def create_mock_masking_result(
    original: str = "Contact john@example.com or call 555-1234",
) -> PIIMaskingResult:
    """Create a mock PIIMaskingResult for testing without Azure."""
    return PIIMaskingResult(
        masked_markdown="Contact [EMAIL] or call [PHONE]",
        entities_found=[
            PIIEntity(
                entity_type=PIIType.EMAIL,
                original_text="john@example.com",
                start=8, end=24,
                replacement="[EMAIL]",
            ),
            PIIEntity(
                entity_type=PIIType.PHONE,
                original_text="555-1234",
                start=33, end=41,
                replacement="[PHONE]",
            ),
        ],
    )
