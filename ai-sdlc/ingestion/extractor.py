"""
Extractor — LLM-based ProcessModel extraction.

Takes PII-masked markdown + flowchart descriptions → ProcessModel JSON.
Includes retry logic (up to 3 attempts) with validation error feedback.
Also provides JSON fast-path validation.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from pydantic import ValidationError

from .prompt_loader import PromptTemplate, load_prompt
from .models import ProcessModel

MAX_RETRIES = 3

RETRY_SUFFIX = """
The previous extraction attempt failed validation with these errors:
{errors}

Please fix these issues and return a corrected JSON object.
Remember:
- step sequences must be contiguous starting from 1
- every actor_id in steps must exist in the actors list
- every step_id referenced in rules/exceptions must exist in steps
- step_ids must be unique
"""


class ExtractionError(Exception):
    """Raised when ProcessModel extraction fails after all retries."""
    pass


@dataclass
class ExtractionResult:
    process_model: ProcessModel
    attempts: int = 1
    raw_responses: list[str] = field(default_factory=list)
    validation_errors: list[str] = field(default_factory=list)


async def extract_process_model(
    masked_markdown: str,
    flowchart_descriptions: str,
    client: Any,  # AsyncAzureOpenAI
    source_file: str = "",
    prompt: PromptTemplate | None = None,
) -> ExtractionResult:
    """
    Extract ProcessModel from masked markdown and flowchart descriptions.

    Retries up to MAX_RETRIES times, feeding validation errors back to the LLM.

    Raises:
        ExtractionError: If all retry attempts fail
    """
    if prompt is None:
        prompt = load_prompt("extraction")

    all_errors: list[str] = []
    raw_responses: list[str] = []

    for attempt in range(1, MAX_RETRIES + 1):
        user_content = prompt.render_user(
            masked_markdown=masked_markdown,
            flowchart_descriptions=flowchart_descriptions,
        )

        # Append retry feedback if not first attempt
        if attempt > 1 and all_errors:
            error_text = "\n".join(all_errors[-5:])
            user_content += RETRY_SUFFIX.format(errors=error_text)

        messages = [
            {"role": "system", "content": prompt.system_prompt},
            {"role": "user", "content": user_content},
        ]

        response = await client.chat.completions.create(
            model=prompt.model,
            messages=messages,
            temperature=prompt.temperature,
            max_tokens=prompt.max_tokens,
        )

        raw_content = response.choices[0].message.content or "{}"
        raw_responses.append(raw_content)

        parsed = _parse_extraction_response(raw_content)
        if parsed is None:
            all_errors.append(f"Attempt {attempt}: Invalid JSON response")
            continue

        try:
            parsed["source_file"] = source_file
            model = ProcessModel.model_validate(parsed)
            return ExtractionResult(
                process_model=model,
                attempts=attempt,
                raw_responses=raw_responses,
                validation_errors=all_errors,
            )
        except ValidationError as e:
            for err in e.errors():
                loc = " → ".join(str(x) for x in err["loc"])
                all_errors.append(f"{loc}: {err['msg']}")

    raise ExtractionError(
        f"Failed to extract valid ProcessModel after {MAX_RETRIES} attempts. "
        f"Errors: {'; '.join(all_errors[-5:])}"
    )


def validate_json_fast_path(file_path: str) -> ProcessModel:
    """
    JSON fast-path: validate a JSON file directly against ProcessModel.

    Raises:
        ExtractionError: If validation fails
    """
    from pathlib import Path

    path = Path(file_path)
    if not path.exists():
        raise ExtractionError(f"File not found: {file_path}")

    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except json.JSONDecodeError as e:
        raise ExtractionError(f"Invalid JSON: {e}")

    try:
        model = ProcessModel.model_validate(data)
        model.source_file = str(path.name)
        return model
    except ValidationError as e:
        errors = []
        for err in e.errors():
            loc = " → ".join(str(x) for x in err["loc"])
            errors.append(f"{loc}: {err['msg']}")
        raise ExtractionError(
            f"JSON validation failed:\n" + "\n".join(errors)
        )


def _parse_extraction_response(raw: str) -> dict | None:
    cleaned = raw.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        data = json.loads(cleaned)
        return data if isinstance(data, dict) else None
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if match:
            try:
                data = json.loads(match.group())
                return data if isinstance(data, dict) else None
            except json.JSONDecodeError:
                pass
        return None


# ── Test helpers ──────────────────────────────────────────────────

def create_mock_extraction_result() -> ExtractionResult:
    model = ProcessModel(
        process_name="Invoice Approval Process",
        description="Standard invoice approval workflow",
        steps=[
            {"step_id": "STEP-001", "sequence": 1, "name": "Submit Invoice",
             "actor_id": "ACT-001", "description": "User submits invoice"},
            {"step_id": "STEP-002", "sequence": 2, "name": "Review Invoice",
             "actor_id": "ACT-002", "description": "Manager reviews",
             "is_decision_node": True},
            {"step_id": "STEP-003", "sequence": 3, "name": "Approve",
             "actor_id": "ACT-002", "description": "Manager approves"},
            {"step_id": "STEP-004", "sequence": 4, "name": "Process Payment",
             "actor_id": "ACT-003", "description": "System processes payment"},
        ],
        actors=[
            {"actor_id": "ACT-001", "name": "Employee", "role": "user",
             "step_ids": ["STEP-001"]},
            {"actor_id": "ACT-002", "name": "Manager", "role": "user",
             "step_ids": ["STEP-002", "STEP-003"]},
            {"actor_id": "ACT-003", "name": "Finance System", "role": "system",
             "step_ids": ["STEP-004"]},
        ],
        business_rules=[
            {"rule_id": "RULE-001", "name": "Approval Threshold",
             "condition": "Invoice amount > $5000",
             "true_branch_step_id": "STEP-003",
             "referenced_step_ids": ["STEP-002"]},
        ],
        extraction_confidence=0.9,
        source_file="test.docx",
    )
    return ExtractionResult(process_model=model, attempts=1, raw_responses=["{}"])
