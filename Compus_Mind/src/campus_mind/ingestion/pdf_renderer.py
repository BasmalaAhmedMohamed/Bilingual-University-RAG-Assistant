"""Render PDF pages to PNG images for VLM extraction and visual page citations."""

import hashlib
from dataclasses import dataclass
from pathlib import Path

import pymupdf


@dataclass(frozen=True)
class RenderedPage:
    page_number: int
    image_path: Path
    width: int
    height: int


def compute_file_sha256(file_path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    hasher = hashlib.sha256()
    with file_path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def render_pdf_pages(
    pdf_path: Path,
    output_dir: Path,
    dpi: int = 200,
) -> list[RenderedPage]:
    """Render every page of a PDF to PNG at the configured DPI."""
    output_dir.mkdir(parents=True, exist_ok=True)
    rendered: list[RenderedPage] = []
    zoom = dpi / 72.0
    matrix = pymupdf.Matrix(zoom, zoom)

    with pymupdf.open(pdf_path) as doc:
        for idx, page in enumerate(doc, start=1):
            pix = page.get_pixmap(matrix=matrix, alpha=False)
            out_path = output_dir / f"page_{idx}.png"
            pix.save(str(out_path))
            rendered.append(
                RenderedPage(
                    page_number=idx,
                    image_path=out_path,
                    width=pix.width,
                    height=pix.height,
                )
            )
    return rendered
