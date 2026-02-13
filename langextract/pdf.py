# Copyright 2025 Google LLC.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""PDF handling module for LangExtract.

Provides text extraction with character-level bounding-box metadata from
PDF files, page rendering to base64 images, and interval-to-bbox mapping
for visualization overlays.

Uses pymupdf's ``rawdict`` output to build text and bbox arrays in
lockstep — no text-matching heuristics, exact offset correspondence by
construction.

Requires the ``pymupdf`` optional dependency::

    pip install langextract[pdf]
"""

from __future__ import annotations

import base64
import dataclasses
import os
from typing import Any


def _import_pymupdf() -> Any:
  """Lazy-import pymupdf with a clear error when it is missing."""
  try:
    import pymupdf  # pylint: disable=import-outside-toplevel,g-import-not-at-top

    return pymupdf
  except ImportError as exc:
    raise ImportError(
        "pymupdf is required for PDF support. "
        "Install it with: pip install langextract[pdf]"
    ) from exc


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class CharBbox:
  """Bounding box for a single character in the PDF.

  Attributes:
    page_index: Zero-based page number.
    x0: Left edge (points).
    y0: Top edge (points).
    x1: Right edge (points).
    y1: Bottom edge (points).
  """

  page_index: int
  x0: float
  y0: float
  x1: float
  y1: float


@dataclasses.dataclass(frozen=True)
class PageInfo:
  """Metadata for a single PDF page.

  Attributes:
    index: Zero-based page number.
    width: Page width in points.
    height: Page height in points.
  """

  index: int
  width: float
  height: float


@dataclasses.dataclass
class PdfContext:
  """Result of loading a PDF: extracted text plus per-character bboxes.

  Attributes:
    text: The concatenated plain text of all pages.
    char_bboxes: Per-character bounding boxes. ``len(char_bboxes) ==
      len(text)``. Entries are ``None`` for synthetic whitespace
      (newlines inserted between lines/blocks/pages).
    pages: Metadata for each page.
    pdf_path: Absolute path to the source PDF file.
  """

  text: str
  char_bboxes: list[CharBbox | None]
  pages: list[PageInfo]
  pdf_path: str


# ---------------------------------------------------------------------------
# Public helpers
# ---------------------------------------------------------------------------


def is_pdf_path(text: str) -> bool:
  """Return ``True`` if *text* looks like a path to an existing PDF file."""
  return text.lower().endswith(".pdf") and os.path.isfile(text)


# ---------------------------------------------------------------------------
# PDF loading
# ---------------------------------------------------------------------------


def load_pdf(path: str) -> PdfContext:
  """Extract text and per-character bounding boxes from a PDF.

  Uses ``page.get_text("rawdict")`` to walk the
  ``blocks → lines → spans → chars`` structure, building the text string
  and ``char_bboxes`` list in lockstep.  Synthetic whitespace (newlines
  between lines, extra newlines between blocks, double-newlines between
  pages) is inserted with ``None`` bboxes.

  Args:
    path: File-system path to a PDF.

  Returns:
    A :class:`PdfContext` with ``len(char_bboxes) == len(text)``.

  Raises:
    FileNotFoundError: If *path* does not exist.
    ValueError: If the PDF is encrypted or contains no extractable text.
  """
  fitz = _import_pymupdf()
  abs_path = os.path.abspath(path)

  if not os.path.isfile(abs_path):
    raise FileNotFoundError(f"PDF file not found: {abs_path}")

  with fitz.open(abs_path) as doc:
    if doc.is_encrypted:
      raise ValueError(
          f"PDF is password-protected and cannot be read: {abs_path}"
      )

    text_parts: list[str] = []
    char_bboxes: list[CharBbox | None] = []
    pages: list[PageInfo] = []

    for page_idx in range(len(doc)):
      page = doc[page_idx]
      pages.append(
          PageInfo(
              index=page_idx, width=page.rect.width, height=page.rect.height
          )
      )

      # Insert page separator before pages after the first.
      if page_idx > 0:
        text_parts.append("\n\n")
        char_bboxes.extend([None, None])

      rawdict = page.get_text("rawdict")
      blocks = rawdict.get("blocks", [])

      first_block = True
      for block in blocks:
        # Skip image blocks.
        if block.get("type", 0) != 0:
          continue

        lines = block.get("lines", [])
        if not lines:
          continue

        # Block separator (extra newline between blocks).
        if not first_block:
          text_parts.append("\n")
          char_bboxes.append(None)
        first_block = False

        first_line = True
        for line in lines:
          # Line separator.
          if not first_line:
            text_parts.append("\n")
            char_bboxes.append(None)
          first_line = False

          for span in line.get("spans", []):
            for char_info in span.get("chars", []):
              c = char_info["c"]
              bbox = char_info["bbox"]
              text_parts.append(c)
              char_bboxes.append(
                  CharBbox(
                      page_index=page_idx,
                      x0=bbox[0],
                      y0=bbox[1],
                      x1=bbox[2],
                      y1=bbox[3],
                  )
              )

  full_text = "".join(text_parts)

  assert len(char_bboxes) == len(full_text), (
      f"char_bboxes length ({len(char_bboxes)}) != "
      f"text length ({len(full_text)})"
  )

  if not full_text.strip():
    raise ValueError(
        "PDF has no extractable text layer. "
        "If this is a scanned document, run OCR first."
    )

  return PdfContext(
      text=full_text,
      char_bboxes=char_bboxes,
      pages=pages,
      pdf_path=abs_path,
  )


# ---------------------------------------------------------------------------
# Interval-to-bbox mapping
# ---------------------------------------------------------------------------


def map_interval_to_bboxes(
    char_start: int,
    char_end: int,
    char_bboxes: list[CharBbox | None],
) -> list[CharBbox]:
  """Return all non-None bboxes within the character interval.

  Args:
    char_start: Inclusive start of the character interval.
    char_end: Exclusive end of the character interval.
    char_bboxes: Per-character bounding boxes (from :class:`PdfContext`).

  Returns:
    A list of :class:`CharBbox` objects (``None`` entries filtered out).
  """
  return [b for b in char_bboxes[char_start:char_end] if b is not None]


def merge_to_line_rects(
    spans: list[CharBbox],
    y_tolerance: float = 3.0,
) -> list[dict]:
  """Merge character bounding boxes into per-line highlight rectangles.

  Characters are grouped by page and approximate y-coordinate.

  Args:
    spans: Character bboxes to merge.
    y_tolerance: Maximum vertical distance (in points) for two characters
      to be considered on the same line.

  Returns:
    A list of dicts, each with keys ``page_index``, ``x0``, ``y0``,
    ``x1``, ``y1``.
  """
  if not spans:
    return []

  # Group by (page_index, approximate y0).
  lines: dict[tuple[int, float], list[CharBbox]] = {}
  for span in spans:
    matched = False
    for key in lines:
      if key[0] == span.page_index and abs(key[1] - span.y0) <= y_tolerance:
        lines[key].append(span)
        matched = True
        break
    if not matched:
      lines[(span.page_index, span.y0)] = [span]

  result: list[dict] = []
  for (page_index, _), group in sorted(lines.items()):
    result.append({
        "page_index": page_index,
        "x0": min(s.x0 for s in group),
        "y0": min(s.y0 for s in group),
        "x1": max(s.x1 for s in group),
        "y1": max(s.y1 for s in group),
    })
  return result


# ---------------------------------------------------------------------------
# Page rendering
# ---------------------------------------------------------------------------


def render_pdf_pages(
    path: str,
    dpi: int = 150,
    page_indices: list[int] | None = None,
    image_format: str = "jpeg",
    jpeg_quality: int = 85,
) -> list[tuple[int, str, str]]:
  """Render PDF pages as base64-encoded images.

  Args:
    path: File-system path to a PDF.
    dpi: Resolution for rendering. Defaults to 150.
    page_indices: Pages to render (zero-based). ``None`` means all pages.
    image_format: ``"jpeg"`` (default) or ``"png"``.
    jpeg_quality: Quality for JPEG encoding (1-100). Ignored for PNG.

  Returns:
    A list of ``(page_index, base64_image_string, mime_type)`` tuples.
  """
  fitz = _import_pymupdf()

  zoom = dpi / 72.0
  matrix = fitz.Matrix(zoom, zoom)

  result: list[tuple[int, str, str]] = []
  with fitz.open(os.path.abspath(path)) as doc:
    if page_indices is None:
      page_indices = list(range(len(doc)))

    for idx in page_indices:
      page = doc[idx]
      if image_format == "jpeg":
        pix = page.get_pixmap(matrix=matrix, alpha=False)
        img_bytes = pix.tobytes("jpeg", jpg_quality=jpeg_quality)
        mime = "image/jpeg"
      else:
        pix = page.get_pixmap(matrix=matrix)
        img_bytes = pix.tobytes("png")
        mime = "image/png"
      b64 = base64.b64encode(img_bytes).decode("ascii")
      result.append((idx, b64, mime))

  return result
