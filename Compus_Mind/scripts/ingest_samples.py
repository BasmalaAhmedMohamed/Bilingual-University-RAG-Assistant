"""CLI script to ingest the three sample PDFs in the workspace root."""

import argparse
import asyncio
from pathlib import Path

from campus_mind.config import get_settings
from campus_mind.container import build_container
from campus_mind.schemas import DocumentCategory, LanguageCode

SAMPLE_DOCS = [
    {
        "filename": "ML_English.pdf",
        "doc_category": DocumentCategory.SUBJECT_MATERIAL,
        "subject_name": "Machine Learning",
        "language": LanguageCode.EN,
    },
    {
        "filename": "اخلاقيات_مهنية.pdf",
        "doc_category": DocumentCategory.SUBJECT_MATERIAL,
        "subject_name": "Professional Ethics",
        "language": LanguageCode.AR,
    },
    {
        "filename": "Rules.pdf",
        "doc_category": DocumentCategory.UNIVERSITY_RULES,
        "subject_name": "University Rules",
        "language": LanguageCode.BILINGUAL,
    },
]


async def run_ingest(root_dir: Path, force: bool) -> None:
    settings = get_settings()
    if not settings.openai_api_key or settings.openai_api_key.startswith("sk-your-"):
        raise SystemExit("ERROR: Set a valid OPENAI_API_KEY in .env before running ingestion.")

    container = build_container(settings)
    await container.startup()
    try:
        for spec in SAMPLE_DOCS:
            pdf_path = root_dir / spec["filename"]
            if not pdf_path.exists():
                print(f"[SKIP] Missing sample file: {pdf_path}")
                continue
            print(
                f"[INGESTING] {pdf_path.name} ({spec['doc_category'].value} / {spec['subject_name']})...",
                flush=True,
            )
            res = await container.ingestion_pipeline.ingest_pdf(
                pdf_path=pdf_path,
                doc_category=spec["doc_category"],
                subject_name=spec["subject_name"],
                language=spec["language"],
                force_reingest=force,
                on_progress=lambda msg: print(f"  [PROGRESS] {msg}", flush=True),
            )
            doc = res.document
            print(
                f"  -> {res.status}: doc_id={doc.doc_id}, pages={doc.page_count}, chunks={doc.chunk_count}"
            )
    finally:
        await container.shutdown()


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest sample Campus Mind PDFs.")
    parser.add_argument("--root", type=Path, default=Path("."), help="Directory containing PDFs.")
    parser.add_argument("--force", action="store_true", help="Re-ingest even if hash exists.")
    args = parser.parse_args()
    asyncio.run(run_ingest(root_dir=args.root, force=args.force))


if __name__ == "__main__":
    main()
