"""Shared test fixtures for demo pipeline tests."""

import json
import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))


VALID_PROCESS_JSON = {
    "process_name": "Invoice Approval Process",
    "description": "Standard 4-step invoice approval workflow",
    "steps": [
        {"step_id": "STEP-001", "sequence": 1, "name": "Submit Invoice",
         "actor_id": "ACT-001", "description": "Employee submits invoice for approval"},
        {"step_id": "STEP-002", "sequence": 2, "name": "Review Invoice",
         "actor_id": "ACT-002", "description": "Manager reviews the submitted invoice",
         "is_decision_node": True, "business_rule_ids": ["RULE-001"]},
        {"step_id": "STEP-003", "sequence": 3, "name": "Approve Payment",
         "actor_id": "ACT-002", "description": "Manager approves and forwards to finance"},
        {"step_id": "STEP-004", "sequence": 4, "name": "Process Payment",
         "actor_id": "ACT-003", "description": "Finance system processes the payment"},
    ],
    "actors": [
        {"actor_id": "ACT-001", "name": "Employee", "role": "user", "step_ids": ["STEP-001"]},
        {"actor_id": "ACT-002", "name": "Manager", "role": "user", "step_ids": ["STEP-002", "STEP-003"]},
        {"actor_id": "ACT-003", "name": "Finance System", "role": "system", "step_ids": ["STEP-004"]},
    ],
    "business_rules": [
        {"rule_id": "RULE-001", "name": "Approval Threshold",
         "condition": "Invoice amount > $5000 requires VP approval",
         "true_branch_step_id": "STEP-003",
         "referenced_step_ids": ["STEP-002"]},
    ],
    "exception_flows": [
        {"exception_id": "EXC-001", "name": "Rejected Invoice",
         "trigger_step_id": "STEP-002", "description": "Invoice rejected by manager",
         "resolution_steps": ["STEP-001"]},
    ],
    "extraction_confidence": 0.92,
}

BROKEN_SCHEMA_JSON = {
    "process_name": "Bad Process",
    "steps": [],
    "actors": [{"actor_id": "ACT-001", "name": "User", "role": "user"}],
}

BROKEN_DUPLICATE_IDS_JSON = {
    "process_name": "Duplicate IDs",
    "steps": [
        {"step_id": "STEP-001", "sequence": 1, "name": "Step A", "actor_id": "ACT-001"},
        {"step_id": "STEP-001", "sequence": 2, "name": "Step B", "actor_id": "ACT-001"},
    ],
    "actors": [{"actor_id": "ACT-001", "name": "User", "role": "user"}],
}

BROKEN_SEQUENCE_JSON = {
    "process_name": "Bad Sequence",
    "steps": [
        {"step_id": "STEP-001", "sequence": 1, "name": "Step A", "actor_id": "ACT-001"},
        {"step_id": "STEP-002", "sequence": 3, "name": "Step B", "actor_id": "ACT-001"},
    ],
    "actors": [{"actor_id": "ACT-001", "name": "User", "role": "user"}],
}


@pytest.fixture
def valid_process_json():
    return VALID_PROCESS_JSON.copy()


@pytest.fixture
def valid_process_json_file(tmp_path):
    path = tmp_path / "valid_process.json"
    with open(path, "w") as f:
        json.dump(VALID_PROCESS_JSON, f)
    return path


@pytest.fixture
def broken_schema_json_file(tmp_path):
    path = tmp_path / "broken.json"
    with open(path, "w") as f:
        json.dump(BROKEN_SCHEMA_JSON, f)
    return path


@pytest.fixture
def mock_openai_client():
    return AsyncMock()


def make_chat_response(content: str):
    """Helper to create a mock chat completion response."""
    response = MagicMock()
    response.choices = [MagicMock()]
    response.choices[0].message.content = content
    return response
