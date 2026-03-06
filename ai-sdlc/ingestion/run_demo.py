"""
Demo Pipeline CLI — Run the ingestion pipeline from the command line.

Usage:
    python run_demo.py <file_path> [--output-dir ./output]

Environment variables (or pass via args):
    DOC_INTELLIGENCE_ENDPOINT
    DOC_INTELLIGENCE_KEY
    AZURE_OPENAI_ENDPOINT
    AZURE_OPENAI_API_KEY
    AZURE_OPENAI_API_VERSION (default: 2024-10-21)
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()


# Add demo_pipeline to path
sys.path.insert(0, str(Path(__file__).parent))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="SDLC AI — Demo Ingestion Pipeline",
    )
    parser.add_argument("file_path", help="Path to input file (DOCX, PDF, or JSON)")
    parser.add_argument("--output-dir", default="./output", help="Output directory")
    parser.add_argument("--di-endpoint", default=os.getenv("DOC_INTELLIGENCE_ENDPOINT", ""))
    parser.add_argument("--di-key", default=os.getenv("DOC_INTELLIGENCE_KEY", ""))
    parser.add_argument("--openai-endpoint", default=os.getenv("AZURE_OPENAI_ENDPOINT", ""))
    parser.add_argument("--openai-key", default=os.getenv("AZURE_OPENAI_API_KEY", ""))
    parser.add_argument(
        "--openai-api-version",
        default=os.getenv("AZURE_OPENAI_API_VERSION", "2024-10-21"),
    )
    return parser.parse_args()


async def main() -> None:
    args = parse_args()

    file_path = Path(args.file_path)
    if not file_path.exists():
        print(f"Error: File not found: {file_path}")
        sys.exit(1)

    print("=" * 60)
    print("  SDLC AI — Demo Ingestion Pipeline")
    print("=" * 60)
    print(f"  Input:  {file_path}")
    print(f"  Output: {args.output_dir}")
    print("=" * 60)

    from pipeline import PipelineConfig, run_pipeline, save_result

    config = PipelineConfig(
        doc_intelligence_endpoint=args.di_endpoint,
        doc_intelligence_key=args.di_key,
        openai_endpoint=args.openai_endpoint,
        openai_api_key=args.openai_key,
        openai_api_version=args.openai_api_version,
    )

    # Validate config for non-JSON files
    from doc_intelligence import detect_format
    from models import FileFormat

    fmt = detect_format(file_path)
    if fmt != FileFormat.JSON:
        if not config.doc_intelligence_endpoint:
            print("Error: DOC_INTELLIGENCE_ENDPOINT required for non-JSON files")
            sys.exit(1)
        if not config.openai_endpoint:
            print("Error: AZURE_OPENAI_ENDPOINT required for non-JSON files")
            sys.exit(1)

    try:
        result = await run_pipeline(file_path=str(file_path), config=config)
        out_path = save_result(result, args.output_dir)

        print("\n" + "=" * 60)
        print("  PIPELINE COMPLETE")
        print("=" * 60)
        print(f"  Process: {result.process_model.process_name}")
        print(f"  Steps:   {result.process_model.step_count}")
        print(f"  Actors:  {result.process_model.actor_count}")
        print(f"  Rules:   {result.process_model.rule_count}")
        print(f"  Format:  {result.file_format.value}")
        print(f"  Fast:    {result.is_json_fast_path}")
        print(f"  PII:     {result.pii_entities_detected} entities masked")
        print(f"  Images:  {result.images_total} total, "
              f"{result.flowcharts_found} flowcharts, "
              f"{result.screenshots_blocked} screenshots blocked")
        print(f"  LLM:     {result.total_llm_calls} calls")
        print(f"  Time:    {result.duration_seconds:.2f}s")
        print(f"  Output:  {out_path}")
        print("=" * 60)

    except Exception as e:
        print(f"\nPipeline failed: {type(e).__name__}: {e}")
        sys.exit(1)


if __name__ == "__main__":
    asyncio.run(main())
