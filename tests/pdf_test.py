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

"""Tests for langextract.pdf module."""

from __future__ import annotations

import os
import tempfile
from unittest import mock

from absl.testing import absltest

from langextract import pdf


def _create_test_pdf(text: str = "Hello world. This is a test document.") -> str:
  """Create a simple test PDF using pymupdf and return the path."""
  fitz = pdf._import_pymupdf()
  tmp = tempfile.NamedTemporaryFile(suffix=".pdf", delete=False)
  tmp.close()

  doc = fitz.open()
  page = doc.new_page()
  page.insert_text((72, 72), text, fontsize=12)
  doc.save(tmp.name)
  doc.close()
  return tmp.name


class IsPdfPathTest(absltest.TestCase):

  def test_existing_pdf_returns_true(self):
    path = _create_test_pdf()
    try:
      self.assertTrue(pdf.is_pdf_path(path))
    finally:
      os.unlink(path)

  def test_non_existing_pdf_returns_false(self):
    self.assertFalse(pdf.is_pdf_path("/tmp/nonexistent_file.pdf"))

  def test_non_pdf_extension_returns_false(self):
    tmp = tempfile.NamedTemporaryFile(suffix=".txt", delete=False)
    tmp.close()
    try:
      self.assertFalse(pdf.is_pdf_path(tmp.name))
    finally:
      os.unlink(tmp.name)

  def test_url_like_string_returns_false(self):
    self.assertFalse(pdf.is_pdf_path("https://example.com/file.pdf"))

  def test_empty_string_returns_false(self):
    self.assertFalse(pdf.is_pdf_path(""))


class LoadPdfTest(absltest.TestCase):

  def test_load_basic_pdf(self):
    path = _create_test_pdf("Hello world.")
    try:
      ctx = pdf.load_pdf(path)
      self.assertIn("Hello", ctx.text)
      self.assertIn("world", ctx.text)
      self.assertEqual(len(ctx.char_bboxes), len(ctx.text))
      self.assertEqual(len(ctx.pages), 1)
      self.assertEqual(ctx.pdf_path, os.path.abspath(path))
    finally:
      os.unlink(path)

  def test_char_bboxes_length_equals_text_length(self):
    path = _create_test_pdf("Hello world.")
    try:
      ctx = pdf.load_pdf(path)
      self.assertEqual(len(ctx.char_bboxes), len(ctx.text))
    finally:
      os.unlink(path)

  def test_non_none_bboxes_have_positive_dimensions(self):
    path = _create_test_pdf("Hello world.")
    try:
      ctx = pdf.load_pdf(path)
      for i, bbox in enumerate(ctx.char_bboxes):
        if bbox is not None:
          self.assertGreater(
              bbox.x1, bbox.x0,
              f"Char {i} ({ctx.text[i]!r}): x1 <= x0",
          )
          self.assertGreaterEqual(
              bbox.y1, bbox.y0,
              f"Char {i} ({ctx.text[i]!r}): y1 < y0",
          )
    finally:
      os.unlink(path)

  def test_page_info(self):
    path = _create_test_pdf()
    try:
      ctx = pdf.load_pdf(path)
      self.assertEqual(len(ctx.pages), 1)
      self.assertEqual(ctx.pages[0].index, 0)
      self.assertGreater(ctx.pages[0].width, 0)
      self.assertGreater(ctx.pages[0].height, 0)
    finally:
      os.unlink(path)

  def test_file_not_found_raises(self):
    with self.assertRaises(FileNotFoundError):
      pdf.load_pdf("/tmp/does_not_exist_at_all.pdf")

  def test_empty_text_raises_value_error(self):
    # Create a PDF with no text content.
    fitz = pdf._import_pymupdf()
    tmp = tempfile.NamedTemporaryFile(suffix=".pdf", delete=False)
    tmp.close()
    doc = fitz.open()
    doc.new_page()  # blank page
    doc.save(tmp.name)
    doc.close()

    try:
      with self.assertRaises(ValueError) as cm:
        pdf.load_pdf(tmp.name)
      self.assertIn("no extractable text", str(cm.exception).lower())
    finally:
      os.unlink(tmp.name)


class MapIntervalToBboxesTest(absltest.TestCase):

  def _make_bboxes(self) -> list[pdf.CharBbox | None]:
    """Build a char_bboxes list for "Hello world This"."""
    bboxes: list[pdf.CharBbox | None] = []
    # "Hello" chars 0-4
    for i in range(5):
      bboxes.append(pdf.CharBbox(0, 10 + i * 8, 10, 18 + i * 8, 20))
    # " " char 5
    bboxes.append(pdf.CharBbox(0, 50, 10, 55, 20))
    # "world" chars 6-10
    for i in range(5):
      bboxes.append(pdf.CharBbox(0, 55 + i * 8, 10, 63 + i * 8, 20))
    # " " char 11
    bboxes.append(None)  # synthetic whitespace
    # "\n" char 12
    bboxes.append(None)
    # "This" chars 13-16
    for i in range(4):
      bboxes.append(pdf.CharBbox(0, 10 + i * 8, 30, 18 + i * 8, 40))
    return bboxes

  def test_single_word(self):
    bboxes = self._make_bboxes()
    result = pdf.map_interval_to_bboxes(0, 5, bboxes)
    self.assertEqual(len(result), 5)
    self.assertEqual(result[0].page_index, 0)

  def test_multi_word(self):
    bboxes = self._make_bboxes()
    result = pdf.map_interval_to_bboxes(0, 11, bboxes)
    # "Hello world" = 11 chars, all non-None
    self.assertEqual(len(result), 11)

  def test_interval_with_none_entries(self):
    bboxes = self._make_bboxes()
    # chars 10-14 spans "d" + None + None + "Th"
    result = pdf.map_interval_to_bboxes(10, 15, bboxes)
    # 5 total chars, 2 are None -> 3 non-None
    self.assertEqual(len(result), 3)

  def test_empty_bboxes(self):
    result = pdf.map_interval_to_bboxes(0, 10, [])
    self.assertEqual(len(result), 0)


class MergeToLineRectsTest(absltest.TestCase):

  def test_single_line(self):
    spans = [
        pdf.CharBbox(0, 10, 10, 18, 20),
        pdf.CharBbox(0, 55, 10, 63, 20),
    ]
    rects = pdf.merge_to_line_rects(spans)
    self.assertEqual(len(rects), 1)
    self.assertEqual(rects[0]["x0"], 10)
    self.assertEqual(rects[0]["x1"], 63)

  def test_two_lines(self):
    spans = [
        pdf.CharBbox(0, 10, 10, 18, 20),
        pdf.CharBbox(0, 10, 40, 18, 50),  # different y
    ]
    rects = pdf.merge_to_line_rects(spans)
    self.assertEqual(len(rects), 2)

  def test_y_tolerance_grouping(self):
    spans = [
        pdf.CharBbox(0, 10, 10.0, 18, 20),
        pdf.CharBbox(0, 55, 11.5, 63, 21),  # within tolerance
    ]
    rects = pdf.merge_to_line_rects(spans, y_tolerance=3.0)
    self.assertEqual(len(rects), 1)

  def test_empty_spans(self):
    self.assertEqual(pdf.merge_to_line_rects([]), [])

  def test_multi_page(self):
    spans = [
        pdf.CharBbox(0, 10, 10, 18, 20),
        pdf.CharBbox(1, 10, 10, 18, 20),  # different page
    ]
    rects = pdf.merge_to_line_rects(spans)
    self.assertEqual(len(rects), 2)
    self.assertEqual(rects[0]["page_index"], 0)
    self.assertEqual(rects[1]["page_index"], 1)


class RenderPdfPagesTest(absltest.TestCase):

  def test_render_all_pages(self):
    path = _create_test_pdf()
    try:
      result = pdf.render_pdf_pages(path)
      self.assertEqual(len(result), 1)
      page_idx, b64, mime = result[0]
      self.assertEqual(page_idx, 0)
      self.assertTrue(len(b64) > 0)
      self.assertEqual(mime, "image/jpeg")
    finally:
      os.unlink(path)

  def test_render_specific_pages(self):
    path = _create_test_pdf()
    try:
      result = pdf.render_pdf_pages(path, page_indices=[0])
      self.assertEqual(len(result), 1)
    finally:
      os.unlink(path)

  def test_render_as_png(self):
    path = _create_test_pdf()
    try:
      result = pdf.render_pdf_pages(path, image_format="png")
      self.assertEqual(len(result), 1)
      _, b64, mime = result[0]
      self.assertEqual(mime, "image/png")
      self.assertTrue(len(b64) > 0)
    finally:
      os.unlink(path)

  def test_jpeg_and_png_both_produce_output(self):
    path = _create_test_pdf()
    try:
      jpeg_result = pdf.render_pdf_pages(path, image_format="jpeg")
      png_result = pdf.render_pdf_pages(path, image_format="png")
      self.assertGreater(len(jpeg_result[0][1]), 0)
      self.assertGreater(len(png_result[0][1]), 0)
      self.assertEqual(jpeg_result[0][2], "image/jpeg")
      self.assertEqual(png_result[0][2], "image/png")
    finally:
      os.unlink(path)


class ImportPymupdfTest(absltest.TestCase):

  def test_import_succeeds(self):
    fitz = pdf._import_pymupdf()
    self.assertIsNotNone(fitz)

  def test_import_error_message(self):
    import builtins
    import sys

    original_import = builtins.__import__
    # Remove pymupdf from the module cache so the import is re-attempted.
    saved = sys.modules.pop("pymupdf", None)

    def fake_import(name, *args, **kwargs):
      if name == "pymupdf":
        raise ModuleNotFoundError(f"No module named '{name}'")
      return original_import(name, *args, **kwargs)

    try:
      with mock.patch("builtins.__import__", side_effect=fake_import):
        with self.assertRaises(ImportError) as cm:
          pdf._import_pymupdf()
        self.assertIn("pip install langextract[pdf]", str(cm.exception))
    finally:
      # Restore pymupdf in sys.modules.
      if saved is not None:
        sys.modules["pymupdf"] = saved


if __name__ == "__main__":
  absltest.main()
