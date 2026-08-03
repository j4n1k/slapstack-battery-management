#!/usr/bin/env python
"""Convert PDF research papers to faithful Markdown for efficient agent use.

Uses `pymupdf4llm` to extract embedded text. Page boundaries are preserved with
explicit markers and the source PDF filename is recorded at the top of each
output file. PDFs without usable embedded text are reported as failed (OCR is
not performed automatically).

Usage:
    python scripts/research/pdf_to_markdown.py <pdf-or-directory> [--force]

By default, PDFs that already have a Markdown sibling (same stem, ``.md``)
beside them are skipped. Pass ``--force`` to overwrite existing Markdown.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pymupdf4llm


def _page_marker(page_number: int, total_pages: int) -> str:
    return f"<!-- Page {page_number} of {total_pages} -->"


def _markdown_path(pdf_path: Path) -> Path:
    return pdf_path.with_suffix(".md")


def convert_pdf(pdf_path: Path) -> tuple[str, bool]:
    """Return ``(markdown, has_usable_text)`` for *pdf_path*.

    The PDF is extracted exactly once. ``has_usable_text`` is False when the
    document contains essentially no embedded text (OCR would be required).
    Page numbers are 0-indexed to match the existing ``docs/research`` Markdown.
    """
    filename = pdf_path.name
    chunks = pymupdf4llm.to_markdown(pdf_path, page_chunks=True, show_progress=False)
    total_pages = len(chunks)

    total_chars = 0
    body_parts: list[str] = []
    for chunk in chunks:
        # pymupdf4llm metadata.page_number is 1-indexed; convert to 0-indexed.
        page_number = chunk.get("metadata", {}).get("page_number", 1) - 1
        text = chunk.get("text", "").strip()
        total_chars += len(text)
        if not text:
            text = "*[No usable embedded text on this page.]*"
        body_parts.append(f"\n\n{_page_marker(page_number, total_pages)}\n\n{text}")

    has_usable_text = total_chars >= 40
    body = "".join(body_parts).strip()
    return f"# Source: `{filename}`\n\n{body}\n", has_usable_text


def find_pdfs(root: Path) -> list[Path]:
    if root.is_file():
        return [root] if root.suffix.lower() == ".pdf" else []
    return sorted(root.rglob("*.pdf"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "path",
        type=Path,
        help="A single PDF file or a directory to scan recursively for PDFs.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing Markdown files even if they already exist.",
    )
    args = parser.parse_args(argv)

    if not args.path.exists():
        print(f"ERROR: path does not exist: {args.path}", file=sys.stderr)
        return 2

    pdfs = find_pdfs(args.path)
    if not pdfs:
        print(f"No PDF files found under: {args.path}")
        return 1

    converted: list[str] = []
    skipped: list[str] = []
    failed: list[str] = []

    for pdf_path in pdfs:
        md_path = _markdown_path(pdf_path)
        if md_path.exists() and not args.force:
            skipped.append(str(pdf_path))
            continue
        try:
            markdown, has_usable_text = convert_pdf(pdf_path)
            if not has_usable_text:
                failed.append(f"{pdf_path} (no usable embedded text; OCR required)")
                continue
            md_path.write_text(markdown, encoding="utf-8")
            converted.append(str(pdf_path))
        except Exception as exc:  # pragma: no cover - error reporting
            failed.append(f"{pdf_path} ({type(exc).__name__}: {exc})")

    print(f"Converted ({len(converted)}):")
    for path in converted:
        print(f"  {path}")
    print(f"Skipped ({len(skipped)}):")
    for path in skipped:
        print(f"  {path}")
    print(f"Failed ({len(failed)}):")
    for path in failed:
        print(f"  {path}")

    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
