"""Tests for doc_intelligence module."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from doc_intelligence import (
    _inject_placeholders, compute_file_hash, create_mock_result, detect_format,
)
from ..ingestion.models import BoundingBox, DocIntelligenceResult, FileFormat, ImageMeta


class TestDetectFormat:
    def test_json(self, tmp_path):
        f = tmp_path / "test.json"; f.write_text("{}")
        assert detect_format(f) == FileFormat.JSON

    def test_docx(self, tmp_path):
        f = tmp_path / "test.docx"; f.write_bytes(b"PK")
        assert detect_format(f) == FileFormat.DOCX

    def test_pdf(self, tmp_path):
        f = tmp_path / "test.pdf"; f.write_bytes(b"%PDF")
        assert detect_format(f) == FileFormat.PDF

    def test_image_png(self, tmp_path):
        f = tmp_path / "test.png"; f.write_bytes(b"\x89PNG")
        assert detect_format(f) == FileFormat.IMAGE

    def test_unknown(self, tmp_path):
        f = tmp_path / "test.xyz"; f.write_text("hello")
        assert detect_format(f) == FileFormat.UNKNOWN


class TestFileHash:
    def test_deterministic(self, tmp_path):
        f = tmp_path / "test.txt"; f.write_text("hello world")
        assert compute_file_hash(f) == compute_file_hash(f)
        assert len(compute_file_hash(f)) == 64

    def test_different_content(self, tmp_path):
        f1 = tmp_path / "a.txt"; f1.write_text("hello")
        f2 = tmp_path / "b.txt"; f2.write_text("world")
        assert compute_file_hash(f1) != compute_file_hash(f2)


class TestPlaceholderInjection:
    def test_replaces_markdown_images(self):
        md = "Text\n\n![alt](image.png)\n\nMore text"
        meta = ImageMeta(image_id="IMG-TEST01", page_number=1,
                         bbox=BoundingBox(x1=0, y1=0, x2=100, y2=100))
        meta.build_placeholder()
        result = _inject_placeholders(md, [meta])
        assert "IMG-TEST01" in result
        assert "![alt](image.png)" not in result

    def test_preserves_non_image_text(self):
        md = "# Heading\n\nParagraph text.\n\n| col1 | col2 |"
        assert _inject_placeholders(md, []) == md

    def test_multiple_images(self):
        md = "![a](1.png)\ntext\n![b](2.png)"
        images = []
        for i in range(2):
            m = ImageMeta(image_id=f"IMG-{i:06d}", page_number=i + 1)
            m.build_placeholder()
            images.append(m)
        result = _inject_placeholders(md, images)
        assert "IMG-000000" in result
        assert "IMG-000001" in result


class TestMockResult:
    def test_creates_valid_result(self):
        result = create_mock_result()
        assert isinstance(result, DocIntelligenceResult)
        assert len(result.images) == 1
        assert "IMG-" in result.markdown

    def test_placeholder_in_markdown(self):
        result = create_mock_result(markdown="Before\n![d](f.png)\nAfter", num_images=1)
        assert "[IMG-" in result.markdown
        assert "![d]" not in result.markdown


class TestImageMeta:
    def test_build_placeholder_with_bbox(self):
        meta = ImageMeta(image_id="IMG-ABC", page_number=3,
                         bbox=BoundingBox(x1=100, y1=200, x2=500, y2=600),
                         caption="Process Flow")
        p = meta.build_placeholder()
        assert "IMG-ABC" in p and "page=3" in p and "bbox=" in p and "Process Flow" in p

    def test_build_placeholder_without_bbox(self):
        meta = ImageMeta(image_id="IMG-X", page_number=1)
        p = meta.build_placeholder()
        assert "page=1" in p and "bbox" not in p

    def test_bounding_box_dimensions(self):
        bbox = BoundingBox(x1=100, y1=200, x2=500, y2=600)
        assert bbox.width == 400 and bbox.height == 400
