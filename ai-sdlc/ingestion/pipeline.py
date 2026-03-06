"""
Pipeline Orchestrator — Wires all demo stages together.

Upload (any format)
  ├─ JSON? → Pydantic validate → output
  └─ DOCX/PDF →
      Stage 1: Doc Intelligence → markdown + images
      Stage 2: LLM PII Masking → masked markdown
      Stage 3: LLM Image Classification → types assigned
      Stage 4: LLM Flowchart Description → text descriptions
      Stage 5: LLM ProcessModel Extraction → ProcessModel JSON
      └─ Output: ProcessModel JSON file
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from models import FileFormat, ImageType, PipelineResult, ProcessModel


@dataclass
class PipelineConfig:
    doc_intelligence_endpoint: str = ""
    doc_intelligence_key: str = ""
    openai_endpoint: str = ""
    openai_api_key: str = ""
    openai_api_version: str = "2024-10-21"
    output_dir: str = "./output"


@dataclass
class PipelineContext:
    """Mutable state passed between stages."""
    file_path: str = ""
    file_format: FileFormat = FileFormat.UNKNOWN
    file_hash: str = ""
    markdown: str = ""
    images_meta: list = field(default_factory=list)
    images_b64: dict = field(default_factory=dict)
    masked_markdown: str = ""
    pii_count: int = 0
    classifications: list = field(default_factory=list)
    allowed_images: list = field(default_factory=list)
    blocked_images: list = field(default_factory=list)
    flowchart_descriptions: list = field(default_factory=list)
    descriptions_text: str = ""
    process_model: ProcessModel | None = None
    llm_calls: int = 0
    errors: list = field(default_factory=list)


async def run_pipeline(
    file_path: str,
    config: PipelineConfig,
    openai_client: Any | None = None,
) -> PipelineResult:
    """Run the full demo pipeline end-to-end."""
    start_time = time.time()
    ctx = PipelineContext(file_path=file_path)

    # ── Detect format ─────────────────────────────────────────
    from doc_intelligence import compute_file_hash, detect_format

    ctx.file_format = detect_format(file_path)
    ctx.file_hash = compute_file_hash(file_path)
    print(f"[Pipeline] Format: {ctx.file_format.value} | Hash: {ctx.file_hash[:12]}...")

    # ── JSON fast-path ────────────────────────────────────────
    if ctx.file_format == FileFormat.JSON:
        print("[Pipeline] JSON fast-path: validating directly...")
        from extractor import validate_json_fast_path

        model = validate_json_fast_path(file_path)
        duration = time.time() - start_time
        print(f"[Pipeline] JSON validated in {duration:.2f}s")
        return PipelineResult(
            process_model=model,
            source_file=str(Path(file_path).name),
            file_format=FileFormat.JSON,
            is_json_fast_path=True,
            duration_seconds=duration,
        )

    # ── Build OpenAI client ───────────────────────────────────
    if openai_client is None:
        openai_client = _create_openai_client(config)

    # ── Stage 1: Doc Intelligence ─────────────────────────────
    print("[Pipeline] Stage 1: Document Intelligence parsing...")
    from doc_intelligence import parse_document

    di_result = await parse_document(
        file_path=file_path,
        endpoint=config.doc_intelligence_endpoint,
        api_key=config.doc_intelligence_key,
    )
    ctx.markdown = di_result.markdown
    ctx.images_meta = di_result.images
    print(
        f"  → {di_result.page_count} pages, {len(di_result.images)} images, "
        f"{di_result.tables_found} tables"
    )

    # ── Stage 2: PII Masking ──────────────────────────────────
    print("[Pipeline] Stage 2: PII masking...")
    from pii_guardrails import mask_pii

    pii_result = await mask_pii(markdown=ctx.markdown, client=openai_client)
    ctx.masked_markdown = pii_result.masked_markdown
    ctx.pii_count = pii_result.entity_count
    ctx.llm_calls += 1
    print(
        f"  → {pii_result.entity_count} PII entities masked "
        f"({pii_result.entity_type_counts})"
    )

    # ── Stage 3: Image Classification ─────────────────────────
    if ctx.images_meta and ctx.images_b64:
        print(f"[Pipeline] Stage 3: Classifying {len(ctx.images_meta)} images...")
        from image_classifier import classify_all_images, filter_allowed_images

        ctx.classifications = await classify_all_images(
            images_b64=ctx.images_b64,
            images_meta=ctx.images_meta,
            client=openai_client,
        )
        ctx.llm_calls += len(ctx.images_meta)
        ctx.allowed_images, ctx.blocked_images = filter_allowed_images(
            ctx.classifications, ctx.images_meta
        )
        print(
            f"  → {len(ctx.allowed_images)} allowed, "
            f"{len(ctx.blocked_images)} blocked"
        )
    else:
        print("[Pipeline] Stage 3: No images with bytes to classify (skipping)")

    # ── Stage 4: Flowchart Description ────────────────────────
    if ctx.allowed_images and ctx.images_b64:
        print(f"[Pipeline] Stage 4: Describing {len(ctx.allowed_images)} flowcharts...")
        from flowchart_describer import (
            describe_all_flowcharts,
            format_descriptions_for_extraction,
        )

        ctx.flowchart_descriptions = await describe_all_flowcharts(
            allowed_images=ctx.allowed_images,
            images_b64=ctx.images_b64,
            client=openai_client,
        )
        ctx.llm_calls += len(ctx.allowed_images)
        ctx.descriptions_text = format_descriptions_for_extraction(
            ctx.flowchart_descriptions
        )
        print(f"  → {len(ctx.flowchart_descriptions)} descriptions generated")
    else:
        print("[Pipeline] Stage 4: No flowcharts to describe (skipping)")
        from flowchart_describer import format_descriptions_for_extraction

        ctx.descriptions_text = format_descriptions_for_extraction([])

    # ── Stage 5: ProcessModel Extraction ──────────────────────
    print("[Pipeline] Stage 5: Extracting ProcessModel...")
    from extractor import extract_process_model

    extraction = await extract_process_model(
        masked_markdown=ctx.masked_markdown,
        flowchart_descriptions=ctx.descriptions_text,
        client=openai_client,
        source_file=str(Path(file_path).name),
    )
    ctx.process_model = extraction.process_model
    ctx.llm_calls += extraction.attempts
    print(
        f"  → Extracted: {extraction.process_model.step_count} steps, "
        f"{extraction.process_model.actor_count} actors, "
        f"{extraction.process_model.rule_count} rules "
        f"(attempts: {extraction.attempts}, "
        f"confidence: {extraction.process_model.extraction_confidence:.2f})"
    )

    # ── Build result ──────────────────────────────────────────
    duration = time.time() - start_time

    flowcharts_count = sum(
        1
        for c in ctx.classifications
        if c.image_type
        in (ImageType.FLOWCHART, ImageType.ARCHITECTURE_DIAGRAM, ImageType.SEQUENCE_DIAGRAM)
    )
    screenshots_count = sum(
        1 for c in ctx.classifications if c.image_type == ImageType.SCREENSHOT
    )

    result = PipelineResult(
        process_model=ctx.process_model,
        source_file=str(Path(file_path).name),
        file_format=ctx.file_format,
        pii_entities_detected=ctx.pii_count,
        images_total=len(ctx.images_meta),
        flowcharts_found=flowcharts_count,
        screenshots_blocked=screenshots_count,
        total_llm_calls=ctx.llm_calls,
        duration_seconds=duration,
    )

    print(
        f"\n[Pipeline] Complete in {duration:.2f}s | "
        f"{ctx.llm_calls} LLM calls | {ctx.pii_count} PII masked"
    )
    return result


def save_result(result: PipelineResult, output_dir: str = "./output") -> Path:
    """Save pipeline result as JSON file."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    out_path = out_dir / f"{result.process_model.process_id}_process_model.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            result.process_model.model_dump(mode="json"),
            f, indent=2, ensure_ascii=False,
        )

    meta_path = out_dir / f"{result.process_model.process_id}_metadata.json"
    meta = {
        "source_file": result.source_file,
        "file_format": result.file_format.value,
        "is_json_fast_path": result.is_json_fast_path,
        "pii_entities_detected": result.pii_entities_detected,
        "images_total": result.images_total,
        "flowcharts_found": result.flowcharts_found,
        "screenshots_blocked": result.screenshots_blocked,
        "total_llm_calls": result.total_llm_calls,
        "duration_seconds": result.duration_seconds,
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(f"[Output] ProcessModel → {out_path}")
    print(f"[Output] Metadata    → {meta_path}")
    return out_path


def _create_openai_client(config: PipelineConfig) -> Any:
    from openai import AsyncAzureOpenAI

    return AsyncAzureOpenAI(
        azure_endpoint=config.openai_endpoint,
        api_key=config.openai_api_key,
        api_version=config.openai_api_version,
    )
