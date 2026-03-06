"""
Prompt Loader — Loads YAML prompt templates and renders them.
Templates use {{variable}} syntax for substitution.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


PROMPTS_DIR = Path(__file__).parent.parent / "prompts" / "ingestion"


@dataclass
class PromptTemplate:
    name: str
    version: str
    system_prompt: str
    user_template: str
    temperature: float = 0.3
    max_tokens: int = 4096
    model: str = "gpt-4o-mini"

    def render_user(self, **kwargs: str) -> str:
        text = self.user_template
        for key, value in kwargs.items():
            text = text.replace(f"{{{{{key}}}}}", str(value))
        unresolved = re.findall(r"\{\{(\w+)\}\}", text)
        if unresolved:
            raise ValueError(f"Unresolved template variables: {unresolved}")
        return text

    def to_messages(self, **kwargs: str) -> list[dict[str, str]]:
        return [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": self.render_user(**kwargs)},
        ]

    def to_messages_with_image(
        self, image_b64: str, mime_type: str = "image/png", **kwargs: str
    ) -> list[dict[str, Any]]:
        user_text = self.render_user(**kwargs)
        return [
            {"role": "system", "content": self.system_prompt},
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:{mime_type};base64,{image_b64}",
                            "detail": "high",
                        },
                    },
                    {"type": "text", "text": user_text},
                ],
            },
        ]


def load_prompt(name: str, prompts_dir: Path | None = None) -> PromptTemplate:
    directory = prompts_dir or PROMPTS_DIR
    path = directory / f"{name}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"Prompt template not found: {path}")

    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    settings = data.get("execution_settings", {})
    return PromptTemplate(
        name=data.get("name", name),
        version=data.get("version", "unknown"),
        system_prompt=data["system_prompt"],
        user_template=data["user_template"],
        temperature=settings.get("temperature", 0.3),
        max_tokens=settings.get("max_tokens", 4096),
        model=settings.get("model", "gpt-4o-mini"),
    )


def list_prompts(prompts_dir: Path | None = None) -> list[str]:
    directory = prompts_dir or PROMPTS_DIR
    return [p.stem for p in directory.glob("*.yaml")]
