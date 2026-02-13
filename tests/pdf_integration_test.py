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

"""End-to-end integration tests for PDF extraction and visualization.

These tests create real PDFs with known text, run the full pipeline
(load_pdf -> char offsets -> map_interval_to_bboxes -> merge_to_line_rects
-> visualization HTML), and verify that the highlight overlay rectangles
land on the correct positions on the rendered page images.
"""

from __future__ import annotations

import base64
import os
import re
import tempfile
from unittest import mock

from absl.testing import absltest

from langextract import data_lib
from langextract import pdf
from langextract import visualization
from langextract.core import data


def _create_pdf_with_known_text(
    lines: list[str],
    fontsize: int = 14,
    x_start: float = 72.0,
    y_start: float = 72.0,
    line_spacing: float = 20.0,
    num_pages: int = 1,
) -> str:
  """Create a PDF with precisely placed text and return the path.

  Args:
    lines: Lines of text to insert.
    fontsize: Font size in points.
    x_start: X coordinate for text insertion.
    y_start: Y coordinate for text insertion.
    line_spacing: Vertical spacing between lines.
    num_pages: Number of pages to create (same text on each).

  Returns:
    Path to the temporary PDF file.
  """
  fitz = pdf._import_pymupdf()
  tmp = tempfile.NamedTemporaryFile(suffix=".pdf", delete=False)
  tmp.close()

  doc = fitz.open()
  for _ in range(num_pages):
    page = doc.new_page()
    for i, line in enumerate(lines):
      y = y_start + i * line_spacing
      page.insert_text((x_start, y), line, fontsize=fontsize)
  doc.save(tmp.name)
  doc.close()
  return tmp.name


class PdfTextExtractionIntegrationTest(absltest.TestCase):
  """Verifies load_pdf extracts text with correct character offsets."""

  def test_char_bboxes_invariant(self):
    """len(char_bboxes) must equal len(text) for any PDF."""
    pdf_path = _create_pdf_with_known_text(
        ["Alice went to the market.", "Bob bought some apples."]
    )
    try:
      ctx = pdf.load_pdf(pdf_path)
      self.assertEqual(len(ctx.char_bboxes), len(ctx.text))
    finally:
      os.unlink(pdf_path)

  def test_char_bboxes_invariant_multipage(self):
    """Invariant holds for multi-page PDFs."""
    pdf_path = _create_pdf_with_known_text(
        ["Page content here."], num_pages=3
    )
    try:
      ctx = pdf.load_pdf(pdf_path)
      self.assertEqual(len(ctx.char_bboxes), len(ctx.text))
    finally:
      os.unlink(pdf_path)

  def test_words_present_in_text(self):
    """Every expected word should appear in the extracted text."""
    pdf_path = _create_pdf_with_known_text(
        ["Alice went to the market.", "Bob bought some apples."]
    )
    try:
      ctx = pdf.load_pdf(pdf_path)
      expected_words = [
          "Alice", "went", "to", "the", "market",
          "Bob", "bought", "some", "apples",
      ]
      for word in expected_words:
        self.assertIn(
            word, ctx.text,
            f"Word {word!r} not found in extracted text"
        )
    finally:
      os.unlink(pdf_path)

  def test_char_bboxes_for_visible_chars_are_non_none(self):
    """Visible (non-whitespace) characters should have non-None bboxes."""
    pdf_path = _create_pdf_with_known_text(["Hello world."])
    try:
      ctx = pdf.load_pdf(pdf_path)
      for i, (ch, bbox) in enumerate(zip(ctx.text, ctx.char_bboxes)):
        if ch.strip():  # visible character
          self.assertIsNotNone(
              bbox,
              f"Visible char {ch!r} at index {i} has None bbox",
          )
    finally:
      os.unlink(pdf_path)

  def test_repeated_words_have_distinct_bboxes(self):
    """Two instances of the same word should map to different x-coordinates."""
    pdf_path = _create_pdf_with_known_text(["the cat and the dog"])
    try:
      ctx = pdf.load_pdf(pdf_path)
      # Find both occurrences of "the" in the text.
      first_pos = ctx.text.find("the")
      self.assertNotEqual(first_pos, -1)
      second_pos = ctx.text.find("the", first_pos + 3)
      self.assertNotEqual(second_pos, -1, "Second 'the' not found")

      bboxes_first = pdf.map_interval_to_bboxes(
          first_pos, first_pos + 3, ctx.char_bboxes
      )
      bboxes_second = pdf.map_interval_to_bboxes(
          second_pos, second_pos + 3, ctx.char_bboxes
      )

      self.assertGreater(len(bboxes_first), 0)
      self.assertGreater(len(bboxes_second), 0)

      # The two "the" instances should have different x0 coordinates.
      x0_first = bboxes_first[0].x0
      x0_second = bboxes_second[0].x0
      self.assertNotAlmostEqual(
          x0_first, x0_second, places=1,
          msg="Both 'the' instances have the same x0 — offset mapping is wrong",
      )
    finally:
      os.unlink(pdf_path)

  def test_substring_find_matches_char_bboxes(self):
    """text[i] should correspond to char_bboxes[i]."""
    pdf_path = _create_pdf_with_known_text(["Patient takes Aspirin daily."])
    try:
      ctx = pdf.load_pdf(pdf_path)
      aspirin_start = ctx.text.find("Aspirin")
      self.assertNotEqual(aspirin_start, -1)
      # Every character in "Aspirin" should have a non-None bbox.
      for offset in range(7):
        bbox = ctx.char_bboxes[aspirin_start + offset]
        self.assertIsNotNone(
            bbox,
            f"Char {ctx.text[aspirin_start + offset]!r} at "
            f"offset {aspirin_start + offset} has None bbox",
        )
    finally:
      os.unlink(pdf_path)


class PdfBboxMappingIntegrationTest(absltest.TestCase):
  """Verifies that char intervals map to plausible bounding boxes."""

  def test_single_word_extraction_has_bbox(self):
    """Extracting 'Aspirin' should yield char bboxes with valid coords."""
    pdf_path = _create_pdf_with_known_text(["Patient takes Aspirin daily."])
    try:
      ctx = pdf.load_pdf(pdf_path)
      start = ctx.text.find("Aspirin")
      self.assertNotEqual(start, -1)
      end = start + len("Aspirin")

      bboxes = pdf.map_interval_to_bboxes(start, end, ctx.char_bboxes)
      self.assertGreater(len(bboxes), 0, "No bboxes found for 'Aspirin'")

      # All returned bboxes should be on page 0.
      for b in bboxes:
        self.assertEqual(b.page_index, 0)
        # Bounding box should be reasonable (positive dimensions).
        self.assertGreater(b.x1, b.x0)
        self.assertGreaterEqual(b.y1, b.y0)
        # Should be within page bounds.
        self.assertGreater(b.x0, 0)
        self.assertGreater(b.y0, 0)
        self.assertLess(b.x1, ctx.pages[0].width)
        self.assertLess(b.y1, ctx.pages[0].height)
    finally:
      os.unlink(pdf_path)

  def test_multi_word_extraction_produces_merged_line_rect(self):
    """'Aspirin daily' should merge into one line rect."""
    pdf_path = _create_pdf_with_known_text(["Patient takes Aspirin daily."])
    try:
      ctx = pdf.load_pdf(pdf_path)
      start = ctx.text.find("Aspirin daily")
      self.assertNotEqual(start, -1)
      end = start + len("Aspirin daily")

      bboxes = pdf.map_interval_to_bboxes(start, end, ctx.char_bboxes)
      self.assertGreater(len(bboxes), 0, "Should find char bboxes")

      rects = pdf.merge_to_line_rects(bboxes)
      # All on same line -> should merge to 1 rect.
      self.assertEqual(len(rects), 1, f"Expected 1 line rect, got {len(rects)}")
      rect = rects[0]
      self.assertEqual(rect["page_index"], 0)
    finally:
      os.unlink(pdf_path)

  def test_multi_line_extraction_produces_multiple_rects(self):
    """An extraction spanning two lines should produce 2 line rects."""
    pdf_path = _create_pdf_with_known_text(
        ["First line words.", "Second line words."],
        line_spacing=25.0,  # ensure distinct y coordinates
    )
    try:
      ctx = pdf.load_pdf(pdf_path)
      # Extract everything.
      start = 0
      end = len(ctx.text)
      bboxes = pdf.map_interval_to_bboxes(start, end, ctx.char_bboxes)
      rects = pdf.merge_to_line_rects(bboxes, y_tolerance=3.0)
      self.assertGreaterEqual(
          len(rects), 2,
          f"Expected >=2 line rects for 2 lines of text, got {len(rects)}",
      )
    finally:
      os.unlink(pdf_path)


class PdfMultiPageIntegrationTest(absltest.TestCase):
  """Tests for multi-page PDFs."""

  def test_two_page_pdf_has_correct_page_count(self):
    pdf_path = _create_pdf_with_known_text(
        ["Page content here."], num_pages=2
    )
    try:
      ctx = pdf.load_pdf(pdf_path)
      self.assertEqual(len(ctx.pages), 2)
      # Char bboxes should reference both pages.
      page_indices = {
          b.page_index for b in ctx.char_bboxes if b is not None
      }
      self.assertEqual(page_indices, {0, 1})
    finally:
      os.unlink(pdf_path)

  def test_two_page_text_separated_by_double_newline(self):
    pdf_path = _create_pdf_with_known_text(
        ["Page content here."], num_pages=2
    )
    try:
      ctx = pdf.load_pdf(pdf_path)
      self.assertIn("\n\n", ctx.text)
    finally:
      os.unlink(pdf_path)


class PdfVisualizationIntegrationTest(absltest.TestCase):
  """End-to-end: create PDF -> build AnnotatedDocument -> visualize."""

  def _create_annotated_doc_from_pdf(
      self,
      pdf_path: str,
      extractions_spec: list[tuple[str, str]],
  ) -> tuple[data.AnnotatedDocument, pdf.PdfContext]:
    """Helper: create an AnnotatedDocument with char intervals from a PDF.

    Args:
      pdf_path: Path to the PDF.
      extractions_spec: List of (extraction_class, extraction_text) tuples.
        Each text must appear in the PDF.

    Returns:
      (AnnotatedDocument, PdfContext) tuple.
    """
    ctx = pdf.load_pdf(pdf_path)
    extractions = []
    for cls, text_to_find in extractions_spec:
      start = ctx.text.find(text_to_find)
      assert start != -1, f"{text_to_find!r} not found in PDF text"
      end = start + len(text_to_find)
      extractions.append(data.Extraction(
          extraction_class=cls,
          extraction_text=text_to_find,
          char_interval=data.CharInterval(start_pos=start, end_pos=end),
      ))

    doc = data.AnnotatedDocument(
        text=ctx.text,
        extractions=extractions,
        source_metadata={"source_type": "pdf", "pdf_path": ctx.pdf_path},
    )
    return doc, ctx

  @mock.patch.object(visualization, "HTML", new=None)
  def test_visualization_contains_page_image(self):
    """HTML output should contain a base64-encoded page image."""
    pdf_path = _create_pdf_with_known_text(["Patient takes Aspirin daily."])
    try:
      doc, _ = self._create_annotated_doc_from_pdf(
          pdf_path, [("MEDICATION", "Aspirin")]
      )
      html_str = visualization.visualize(doc)

      # Accept either JPEG or PNG.
      self.assertRegex(html_str, r'data:image/(jpeg|png);base64,')
      match = re.search(
          r'data:image/(jpeg|png);base64,([A-Za-z0-9+/=]+)', html_str
      )
      self.assertIsNotNone(match, "No base64 image found in HTML")
      img_bytes = base64.b64decode(match.group(2))
      self.assertGreater(len(img_bytes), 0)
    finally:
      os.unlink(pdf_path)

  @mock.patch.object(visualization, "HTML", new=None)
  def test_visualization_highlight_rects_have_correct_data_idx(self):
    """Each extraction should have highlight rects with matching data-idx."""
    pdf_path = _create_pdf_with_known_text(
        ["Alice went to the market.", "Bob bought some apples."]
    )
    try:
      doc, _ = self._create_annotated_doc_from_pdf(
          pdf_path,
          [("PERSON", "Alice"), ("PERSON", "Bob")],
      )
      html_str = visualization.visualize(doc)

      # Should have highlight rects for both extractions.
      idx_0_rects = re.findall(r'data-idx="0"', html_str)
      idx_1_rects = re.findall(r'data-idx="1"', html_str)
      self.assertGreater(
          len(idx_0_rects), 0,
          "No highlight rect with data-idx='0' for 'Alice'",
      )
      self.assertGreater(
          len(idx_1_rects), 0,
          "No highlight rect with data-idx='1' for 'Bob'",
      )
    finally:
      os.unlink(pdf_path)

  @mock.patch.object(visualization, "HTML", new=None)
  def test_highlight_rects_have_percentage_coordinates(self):
    """Highlight rect styles should use percentage-based positioning."""
    pdf_path = _create_pdf_with_known_text(["Patient takes Aspirin daily."])
    try:
      doc, ctx = self._create_annotated_doc_from_pdf(
          pdf_path, [("MEDICATION", "Aspirin")]
      )
      html_str = visualization.visualize(doc)

      # Extract all highlight rect style attributes.
      rect_styles = re.findall(
          r'class="lx-pdf-highlight-rect[^"]*"[^>]*style="([^"]*)"', html_str
      )
      self.assertGreater(len(rect_styles), 0, "No highlight rect styles found")

      for style in rect_styles:
        # Each should have left, top, width, height as percentages.
        self.assertRegex(style, r'left:\d+\.\d+%', f"No left% in: {style}")
        self.assertRegex(style, r'top:\d+\.\d+%', f"No top% in: {style}")
        self.assertRegex(style, r'width:\d+\.\d+%', f"No width% in: {style}")
        self.assertRegex(style, r'height:\d+\.\d+%', f"No height% in: {style}")

        # Extract numerical values and verify they're within page bounds.
        left = float(re.search(r'left:([\d.]+)%', style).group(1))
        top = float(re.search(r'top:([\d.]+)%', style).group(1))
        width = float(re.search(r'width:([\d.]+)%', style).group(1))
        height = float(re.search(r'height:([\d.]+)%', style).group(1))

        self.assertGreaterEqual(left, 0.0)
        self.assertLess(left, 100.0, f"left={left}% is off-page")
        self.assertGreaterEqual(top, 0.0)
        self.assertLess(top, 100.0, f"top={top}% is off-page")
        self.assertGreater(width, 0.0)
        self.assertLessEqual(left + width, 100.5)  # small tolerance
        self.assertGreater(height, 0.0)
        self.assertLessEqual(top + height, 100.5)
    finally:
      os.unlink(pdf_path)

  @mock.patch.object(visualization, "HTML", new=None)
  def test_highlight_rect_y_position_reflects_text_line(self):
    """Highlights for text on different lines should have different y%."""
    pdf_path = _create_pdf_with_known_text(
        ["Alice is on line one.", "Bob is on line two."],
        line_spacing=30.0,
    )
    try:
      doc, _ = self._create_annotated_doc_from_pdf(
          pdf_path, [("PERSON", "Alice"), ("PERSON", "Bob")]
      )
      html_str = visualization.visualize(doc)

      # Get top% for each extraction's highlight rects.
      rects_idx_0 = re.findall(
          r'data-idx="0"[^>]*style="[^"]*top:([\d.]+)%', html_str
      )
      rects_idx_1 = re.findall(
          r'data-idx="1"[^>]*style="[^"]*top:([\d.]+)%', html_str
      )

      self.assertGreater(len(rects_idx_0), 0)
      self.assertGreater(len(rects_idx_1), 0)

      top_alice = float(rects_idx_0[0])
      top_bob = float(rects_idx_1[0])

      # Bob's line is below Alice's, so top% should be larger.
      self.assertGreater(
          top_bob, top_alice,
          f"Bob (top={top_bob}%) should be below Alice (top={top_alice}%)",
      )
    finally:
      os.unlink(pdf_path)

  @mock.patch.object(visualization, "HTML", new=None)
  def test_first_extraction_rect_is_active(self):
    """The first extraction's highlight rects should have lx-active class."""
    pdf_path = _create_pdf_with_known_text(
        ["Alice went to the market.", "Bob bought some apples."]
    )
    try:
      doc, _ = self._create_annotated_doc_from_pdf(
          pdf_path, [("PERSON", "Alice"), ("PERSON", "Bob")]
      )
      html_str = visualization.visualize(doc)

      # First extraction (data-idx="0") should have lx-active.
      active_rects = re.findall(
          r'class="lx-pdf-highlight-rect lx-active"[^>]*data-idx="(\d+)"',
          html_str,
      )
      self.assertGreater(len(active_rects), 0, "No active rects found")
      for idx in active_rects:
        self.assertEqual(idx, "0", "Only data-idx=0 should be active initially")

      # Second extraction should NOT have lx-active.
      active_idx_1 = re.findall(
          r'class="lx-pdf-highlight-rect lx-active"[^>]*data-idx="1"',
          html_str,
      )
      self.assertEqual(len(active_idx_1), 0)
    finally:
      os.unlink(pdf_path)

  @mock.patch.object(visualization, "HTML", new=None)
  def test_visualization_has_controls_and_javascript(self):
    """Output should include animation controls and JavaScript."""
    pdf_path = _create_pdf_with_known_text(["Patient takes Aspirin daily."])
    try:
      doc, _ = self._create_annotated_doc_from_pdf(
          pdf_path, [("MEDICATION", "Aspirin")]
      )
      html_str = visualization.visualize(doc)

      self.assertIn("nextExtraction", html_str)
      self.assertIn("prevExtraction", html_str)
      self.assertIn("progressSlider", html_str)
      self.assertIn("<script>", html_str)
      # JS should reference pdf-specific selectors.
      self.assertIn("lx-pdf-highlight-rect", html_str)
    finally:
      os.unlink(pdf_path)

  @mock.patch.object(visualization, "HTML", new=None)
  def test_visualization_has_both_css_blocks(self):
    """Output should contain both the base CSS and PDF-specific CSS."""
    pdf_path = _create_pdf_with_known_text(["Patient takes Aspirin daily."])
    try:
      doc, _ = self._create_annotated_doc_from_pdf(
          pdf_path, [("MEDICATION", "Aspirin")]
      )
      html_str = visualization.visualize(doc)

      self.assertIn("lx-animated-wrapper", html_str)  # base CSS
      self.assertIn("lx-pdf-pages-container", html_str)  # PDF CSS
      self.assertIn("lx-pdf-highlight-rect", html_str)  # PDF CSS
      self.assertIn("lx-controls", html_str)  # base CSS
    finally:
      os.unlink(pdf_path)

  @mock.patch.object(visualization, "HTML", new=None)
  def test_explicit_pdf_path_overrides_source_metadata(self):
    """Explicit pdf_path kwarg should override source_metadata."""
    pdf_path = _create_pdf_with_known_text(["Patient takes Aspirin daily."])
    try:
      ctx = pdf.load_pdf(pdf_path)
      start = ctx.text.find("Aspirin")
      end = start + len("Aspirin")

      doc = data.AnnotatedDocument(
          text=ctx.text,
          extractions=[data.Extraction(
              extraction_class="MEDICATION",
              extraction_text="Aspirin",
              char_interval=data.CharInterval(start_pos=start, end_pos=end),
          )],
          # Intentionally wrong path in metadata.
          source_metadata={
              "source_type": "pdf",
              "pdf_path": "/nonexistent/fake.pdf",
          },
      )

      # Explicit pdf_path should work even though metadata path is wrong.
      html_str = visualization.visualize(doc, pdf_path=pdf_path)
      self.assertIn("lx-pdf-page", html_str)
    finally:
      os.unlink(pdf_path)

  @mock.patch.object(visualization, "HTML", new=None)
  def test_only_pages_with_highlights_are_rendered(self):
    """For a multi-page PDF, only pages with extractions should be rendered."""
    pdf_path = _create_pdf_with_known_text(
        ["Page content here."], num_pages=3
    )
    try:
      ctx = pdf.load_pdf(pdf_path)
      # Find text on page 0 only.
      start = ctx.text.find("Page")
      end = start + len("Page")

      doc = data.AnnotatedDocument(
          text=ctx.text,
          extractions=[data.Extraction(
              extraction_class="KEYWORD",
              extraction_text="Page",
              char_interval=data.CharInterval(start_pos=start, end_pos=end),
          )],
          source_metadata={"source_type": "pdf", "pdf_path": ctx.pdf_path},
      )
      html_str = visualization.visualize(doc)

      # Count rendered page divs.
      page_divs = re.findall(r'class="lx-pdf-page"', html_str)
      # The extraction is on page 0, so only page 0 should be rendered.
      self.assertEqual(
          len(page_divs), 1,
          f"Expected 1 rendered page, got {len(page_divs)}",
      )
    finally:
      os.unlink(pdf_path)

  @mock.patch.object(visualization, "HTML", new=None)
  def test_pdf_hover_tooltips_present(self):
    """Highlight rects should have tooltip children."""
    pdf_path = _create_pdf_with_known_text(["Patient takes Aspirin daily."])
    try:
      doc, _ = self._create_annotated_doc_from_pdf(
          pdf_path, [("MEDICATION", "Aspirin")]
      )
      html_str = visualization.visualize(doc)
      self.assertIn("lx-pdf-tooltip", html_str)
    finally:
      os.unlink(pdf_path)

  @mock.patch.object(visualization, "HTML", new=None)
  def test_keyboard_navigation_js_present(self):
    """JS should include keydown listener for arrow key navigation."""
    pdf_path = _create_pdf_with_known_text(["Patient takes Aspirin daily."])
    try:
      doc, _ = self._create_annotated_doc_from_pdf(
          pdf_path, [("MEDICATION", "Aspirin")]
      )
      html_str = visualization.visualize(doc)
      self.assertIn("keydown", html_str)
      self.assertIn("ArrowRight", html_str)
      self.assertIn("ArrowLeft", html_str)
    finally:
      os.unlink(pdf_path)


class PdfSerializationRoundTripTest(absltest.TestCase):
  """Verifies that source_metadata survives dict serialization round-trip."""

  def test_source_metadata_round_trip(self):
    doc = data.AnnotatedDocument(
        text="Sample text.",
        extractions=[
            data.Extraction(
                extraction_class="TEST",
                extraction_text="Sample",
                char_interval=data.CharInterval(start_pos=0, end_pos=6),
            )
        ],
        source_metadata={"source_type": "pdf", "pdf_path": "/tmp/test.pdf"},
    )

    # Serialize.
    doc_dict = data_lib.annotated_document_to_dict(doc)
    self.assertEqual(
        doc_dict["source_metadata"],
        {"source_type": "pdf", "pdf_path": "/tmp/test.pdf"},
    )

    # Deserialize.
    restored = data_lib.dict_to_annotated_document(doc_dict)
    self.assertEqual(restored.source_metadata, doc.source_metadata)
    self.assertEqual(restored.source_metadata["source_type"], "pdf")
    self.assertEqual(restored.source_metadata["pdf_path"], "/tmp/test.pdf")

  def test_none_source_metadata_round_trip(self):
    doc = data.AnnotatedDocument(text="Sample text.", extractions=[])
    doc_dict = data_lib.annotated_document_to_dict(doc)
    restored = data_lib.dict_to_annotated_document(doc_dict)
    self.assertIsNone(restored.source_metadata)


class PdfColorAssignmentTest(absltest.TestCase):
  """Verifies that extraction classes get correct colors in HTML."""

  @mock.patch.object(visualization, "HTML", new=None)
  def test_different_classes_get_different_colors(self):
    pdf_path = _create_pdf_with_known_text(
        ["Alice takes Aspirin for headache."]
    )
    try:
      ctx = pdf.load_pdf(pdf_path)
      alice_start = ctx.text.find("Alice")
      aspirin_start = ctx.text.find("Aspirin")

      doc = data.AnnotatedDocument(
          text=ctx.text,
          extractions=[
              data.Extraction(
                  extraction_class="PERSON",
                  extraction_text="Alice",
                  char_interval=data.CharInterval(
                      start_pos=alice_start,
                      end_pos=alice_start + len("Alice"),
                  ),
              ),
              data.Extraction(
                  extraction_class="MEDICATION",
                  extraction_text="Aspirin",
                  char_interval=data.CharInterval(
                      start_pos=aspirin_start,
                      end_pos=aspirin_start + len("Aspirin"),
                  ),
              ),
          ],
          source_metadata={"source_type": "pdf", "pdf_path": ctx.pdf_path},
      )
      html_str = visualization.visualize(doc)

      # Extract background colors from the two different data-idx rects.
      colors_0 = re.findall(
          r'data-idx="0"[^>]*background-color:(#[0-9a-fA-F]+)',
          html_str,
      )
      colors_1 = re.findall(
          r'data-idx="1"[^>]*background-color:(#[0-9a-fA-F]+)',
          html_str,
      )
      self.assertGreater(len(colors_0), 0)
      self.assertGreater(len(colors_1), 0)
      # MEDICATION and PERSON should get different palette colors.
      self.assertNotEqual(
          colors_0[0], colors_1[0],
          "Different extraction classes should get different colors",
      )
    finally:
      os.unlink(pdf_path)


if __name__ == "__main__":
  absltest.main()
