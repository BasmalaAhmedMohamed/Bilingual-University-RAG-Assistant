"""OpenAI Vision layout-aware OCR and structured JSON extraction for PDF page images."""

import asyncio
import base64
import time
from collections.abc import Callable
from pathlib import Path

from openai import AsyncOpenAI

from campus_mind.ingestion.pdf_renderer import RenderedPage
from campus_mind.schemas import ExtractedBlock, PageExtraction
from campus_mind.utils.arabic import normalize_unicode_display

VLM_EXTRACTION_SYSTEM_PROMPT = """You are an expert bilingual (Arabic and English) document layout extractor for a university RAG system.
Given a rendered PNG image of a single PDF page, extract ALL information faithfully into structured blocks from top to bottom.

Rules:
1. Language & Script Fidelity:
   - Write all Arabic text in clean, standard UTF-8 Arabic (never Arabic Presentation Forms or broken ligatures).
   - Preserve exact English terms, formulas, numbers, times, dates, and percentages.
   - Do not translate prose; extract it in the language shown on the page.
2. Tables (Arabic RTL, English LTR, or Mixed):
   - Convert every table into a clean GitHub-flavored Markdown table (`block_type="table_markdown"`).
   - For RTL Arabic tables, read columns carefully from right to left so every row's values align accurately with their exact headers (e.g., employee name, arrival time, departure time, work hours).
3. Charts & Graphs (`block_type="chart_summary"`):
   - Transcribe the chart title, X-axis and Y-axis labels/units, and every plotted data point or trend clearly (e.g., year -> value).
4. Flowcharts, UML Diagrams & Schematics (`block_type="diagram_flow"`):
   - Describe every node, decision diamond, branch condition (Yes/No, error, submit), and directional flow step-by-step, including all leaf items/algorithms listed inside diagrams.
5. Numbered Rules & Lists (`block_type="numbered_rules"`):
   - Preserve exact item numbering (1, 2, 3...) and wording.
6. Bilingual Search Keywords:
   - For every block, generate 5 to 10 concise search keywords in BOTH Arabic and English (e.g., ["supervised learning", "التعلم الخاضع للإشراف", "classification", "التصنيف"]) to support cross-lingual retrieval.
"""


def _encode_image_base64(image_path: Path) -> str:
    return base64.b64encode(image_path.read_bytes()).decode("ascii")


def _normalize_extraction(extraction: PageExtraction, page_number: int) -> PageExtraction:
    normalized_headings = [normalize_unicode_display(h) for h in extraction.section_headings if h.strip()]
    normalized_blocks: list[ExtractedBlock] = []
    for block in extraction.blocks:
        clean_content = normalize_unicode_display(block.content)
        if not clean_content:
            continue
        clean_heading = normalize_unicode_display(block.heading) if block.heading else None
        clean_keywords = [normalize_unicode_display(k) for k in block.bilingual_keywords if k.strip()]
        normalized_blocks.append(
            ExtractedBlock(
                block_type=block.block_type,
                heading=clean_heading or None,
                content=clean_content,
                bilingual_keywords=clean_keywords,
            )
        )
    return PageExtraction(
        page_number=page_number,
        detected_language=extraction.detected_language,
        section_headings=normalized_headings,
        blocks=normalized_blocks,
    )


class VLMPageExtractor:
    """Extracts structured bilingual layout JSON from rendered PDF page PNGs via OpenAI Vision."""

    def __init__(self, client: AsyncOpenAI, model: str, max_concurrency: int = 4) -> None:
        self._client = client
        self._model = model
        self._semaphore = asyncio.Semaphore(max_concurrency)

    async def extract_page(
        self,
        rendered_page: RenderedPage,
        doc_name: str,
        subject_name: str,
    ) -> PageExtraction:
        """Extract structured layout blocks from a single rendered page PNG."""
        image_b64 = _encode_image_base64(rendered_page.image_path)
        user_text = (
            f"Document: {doc_name}\n"
            f"Subject/Category Label: {subject_name}\n"
            f"Page Number: {rendered_page.page_number}\n"
            "Extract every visible text block, rule, table, chart, and diagram on this page."
        )

        async with self._semaphore:
            completion = await self._client.beta.chat.completions.parse(
                model=self._model,
                temperature=0.0,
                messages=[
                    {"role": "system", "content": VLM_EXTRACTION_SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": user_text},
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/png;base64,{image_b64}",
                                    "detail": "high",
                                },
                            },
                        ],
                    },
                ],
                response_format=PageExtraction,
            )

        parsed = completion.choices[0].message.parsed
        if parsed is None:
            raise ValueError(
                f"OpenAI Vision returned empty structured output for {doc_name} page {rendered_page.page_number}"
            )
        return _normalize_extraction(parsed, page_number=rendered_page.page_number)

    async def extract_document_pages(
        self,
        rendered_pages: list[RenderedPage],
        doc_name: str,
        subject_name: str,
        on_page_done: Callable[[int, int, float], None] | None = None,
    ) -> list[PageExtraction]:
        """Extract all pages of a PDF concurrently under semaphore limits."""
        total = len(rendered_pages)

        async def _run_one(page: RenderedPage) -> PageExtraction:
            t0 = time.perf_counter()
            extraction = await self.extract_page(
                page, doc_name=doc_name, subject_name=subject_name
            )
            if on_page_done is not None:
                on_page_done(page.page_number, total, time.perf_counter() - t0)
            return extraction

        tasks = [asyncio.create_task(_run_one(page)) for page in rendered_pages]
        results = await asyncio.gather(*tasks)
        return sorted(results, key=lambda p: p.page_number)
