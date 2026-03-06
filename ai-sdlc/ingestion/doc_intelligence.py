"""
Doc Intelligence — Azure AI Document Intelligence wrapper.

Parses DOCX/PDF into markdown with image placeholders.
Images extracted with full metadata (page, bbox, caption, surrounding text).
Markdown gets clean placeholders: [IMG-XXXXXX: page=3, bbox=(...), caption="..."]
"""

from __future__ import annotations

import hashlib
import re
import uuid
from pathlib import Path
from typing import Any

from models import BoundingBox, DocIntelligenceResult, FileFormat, ImageMeta
import os

def detect_format(file_path: str | Path) -> FileFormat:
    """Detect file format from extension."""
    suffix = Path(file_path).suffix.lower()
    mapping = {
        ".json": FileFormat.JSON, ".docx": FileFormat.DOCX,
        ".pdf": FileFormat.PDF, ".png": FileFormat.IMAGE,
        ".jpg": FileFormat.IMAGE, ".jpeg": FileFormat.IMAGE,
        ".tiff": FileFormat.IMAGE, ".bmp": FileFormat.IMAGE,
    }
    return mapping.get(suffix, FileFormat.UNKNOWN)


def compute_file_hash(file_path: str | Path) -> str:
    """SHA256 hash of the file for dedup."""
    sha = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            sha.update(chunk)
    return sha.hexdigest()


async def parse_document(
    file_path: str | Path,
    endpoint: str,
    api_key: str,
) -> DocIntelligenceResult:
    """
    Parse a document using Azure AI Document Intelligence.
    """
    from azure.ai.documentintelligence import DocumentIntelligenceClient
    from azure.core.credentials import AzureKeyCredential

    file_path = Path(file_path)
    if not file_path.exists():
        raise FileNotFoundError(f"Document not found: {file_path}")

    client = DocumentIntelligenceClient(
        endpoint=endpoint,
        credential=AzureKeyCredential(api_key),
    )

    with open(file_path, "rb") as f:
        file_bytes = f.read()

    poller = client.begin_analyze_document(
        "prebuilt-layout",
        body=file_bytes,
        content_type="application/octet-stream",
        output_content_format="markdown",
    )
    result = poller.result()

    raw_markdown = result.content or ""

    images: list[ImageMeta] = []
    if result.figures:
        for idx, figure in enumerate(result.figures):
            images.append(_extract_figure_meta(figure, idx))

    page_count = len(result.pages) if result.pages else 0
    tables_found = len(result.tables) if result.tables else 0
    links_found = len(re.findall(r"\[([^\]]+)\]\(([^)]+)\)", raw_markdown))

    markdown = _inject_placeholders(raw_markdown, images)

    return DocIntelligenceResult(
        markdown=markdown,
        images=images,
        page_count=page_count,
        tables_found=tables_found,
        links_found=links_found,
        raw_markdown=raw_markdown,
    )


def _extract_figure_meta(figure: Any, index: int) -> ImageMeta:
    """Extract metadata from a Doc Intelligence figure object."""
    page_number = 1
    bbox = None
    if figure.bounding_regions and len(figure.bounding_regions) > 0:
        region = figure.bounding_regions[0]
        page_number = region.page_number or 1
        if region.polygon and len(region.polygon) >= 4:
            xs = [region.polygon[i] for i in range(0, len(region.polygon), 2)]
            ys = [region.polygon[i] for i in range(1, len(region.polygon), 2)]
            bbox = BoundingBox(x1=min(xs), y1=min(ys), x2=max(xs), y2=max(ys))

    caption = None
    if hasattr(figure, "caption") and figure.caption:
        caption = (
            figure.caption.content
            if hasattr(figure.caption, "content")
            else str(figure.caption)
        )

    meta = ImageMeta(
        image_id=f"IMG-{uuid.uuid4().hex[:6].upper()}",
        page_number=page_number,
        bbox=bbox,
        caption=caption,
        width_px=int(bbox.width) if bbox else None,
        height_px=int(bbox.height) if bbox else None,
    )
    meta.build_placeholder()
    return meta


def _inject_placeholders(raw_markdown: str, images: list[ImageMeta]) -> str:
    """
    Replace inline image references in markdown with our placeholders.

    Handles:
    - ![alt](url) markdown image syntax
    - ::: figure markers from Doc Intelligence
    """
    markdown = raw_markdown

    # Replace ![alt](url) patterns
    img_pattern = re.compile(r"!\[([^\]]*)\]\([^)]*\)")
    img_matches = list(img_pattern.finditer(markdown))

    for i, match in enumerate(reversed(img_matches)):
        if i < len(images):
            image_meta = images[len(images) - 1 - i]
            start = max(0, match.start() - 200)
            end = min(len(markdown), match.end() + 200)
            image_meta.surrounding_text = markdown[start:end].strip()
            markdown = (
                markdown[: match.start()]
                + image_meta.placeholder
                + markdown[match.end() :]
            )

    # Handle ::: figure markers from DI
    figure_pattern = re.compile(
        r":::?\s*figure.*?:::?", re.DOTALL | re.IGNORECASE
    )
    fig_matches = list(figure_pattern.finditer(markdown))
    used = len(img_matches)
    for i, match in enumerate(reversed(fig_matches)):
        img_idx = len(images) - 1 - used - i
        if img_idx >= 0:
            image_meta = images[img_idx]
            start = max(0, match.start() - 200)
            end = min(len(markdown), match.end() + 200)
            image_meta.surrounding_text = markdown[start:end].strip()
            markdown = (
                markdown[: match.start()]
                + image_meta.placeholder
                + markdown[match.end() :]
            )

    return markdown


# ── Test helpers ──────────────────────────────────────────────────

def create_mock_result(
    markdown: str = "# Test Process\n\nStep 1: Start\n\n![diagram](fig1.png)\n\nStep 2: End",
    num_images: int = 1,
    page_count: int = 3,
    tables: int = 1,
) -> DocIntelligenceResult:
    """Create a mock DocIntelligenceResult for testing without Azure."""
    images = []
    for i in range(num_images):
        meta = ImageMeta(
            image_id=f"IMG-{i:06d}",
            page_number=i + 1,
            bbox=BoundingBox(x1=100, y1=200, x2=500, y2=600),
            caption=f"Figure {i + 1}",
            surrounding_text="test context",
        )
        meta.build_placeholder()
        images.append(meta)

    md_with_placeholders = _inject_placeholders(markdown, images)

    return DocIntelligenceResult(
        markdown=md_with_placeholders,
        images=images,
        page_count=page_count,
        tables_found=tables,
        links_found=0,
        raw_markdown=markdown,
    )
