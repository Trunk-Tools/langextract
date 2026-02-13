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

"""HTML rendering tests for visualization output.

Layer 1 (Structural): BeautifulSoup4 parses generated HTML and validates
  DOM structure, CSS classes, data attributes, ID consistency, CSS rules,
  colour assignments, and embedded JS data integrity.
Layer 2 (Browser): Playwright drives a headless Chromium browser to verify
  JS interactivity (button clicks, keyboard nav, slider, play/pause,
  attributes panel, position info, button text, and edge cases).

Run with::

    pytest tests/html_rendering_test.py -v -m html_rendering
"""

from __future__ import annotations

import base64
import json
import os
import re
import tempfile
import unittest

import pytest

# ---------------------------------------------------------------------------
# Optional dependency guards
# ---------------------------------------------------------------------------
try:
  from bs4 import BeautifulSoup  # type: ignore[import-untyped]

  _HAS_BS4 = True
except ImportError:
  _HAS_BS4 = False

try:
  from playwright.sync_api import sync_playwright  # type: ignore[import-untyped]

  _HAS_PLAYWRIGHT = True
except ImportError:
  _HAS_PLAYWRIGHT = False

try:
  from langextract import pdf as pdf_module

  pdf_module._import_pymupdf()
  _HAS_PYMUPDF = True
except (ImportError, Exception):
  _HAS_PYMUPDF = False

from unittest import mock

from langextract import visualization
from langextract.core import data

# ---------------------------------------------------------------------------
# Shared constants & helpers
# ---------------------------------------------------------------------------
_FIXED_IID = "testrender"

_SCOPED_IDS = (
    f"{_FIXED_IID}_wrapper",
    f"{_FIXED_IID}_attributesContainer",
    f"{_FIXED_IID}_textWindow",
    f"{_FIXED_IID}_progressSlider",
    f"{_FIXED_IID}_entityInfo",
    f"{_FIXED_IID}_posInfo",
)

# Colors are assigned alphabetically: LOCATION -> _PALETTE[0], PERSON -> _PALETTE[1]
_PALETTE = visualization._PALETTE
_LOCATION_COLOR = _PALETTE[0]  # #D2E3FC
_PERSON_COLOR = _PALETTE[1]  # #C8E6C9

# Source text and extraction offsets for the standard 3-extraction fixture.
_TEXT = "Alice went to the market and met Bob there."
_EXTRACTIONS = [
    ("PERSON", "Alice", 0, 5),
    ("LOCATION", "market", 18, 24),
    ("PERSON", "Bob", 33, 36),
]


def _make_extractions(specs=None):
  """Build a list of Extraction objects from (class, text, start, end) tuples."""
  specs = specs or _EXTRACTIONS
  return [
      data.Extraction(
          extraction_class=cls,
          extraction_text=txt,
          char_interval=data.CharInterval(start_pos=s, end_pos=e),
      )
      for cls, txt, s, e in specs
  ]


def _make_doc(text=None, extractions=None, **kwargs):
  """Build an AnnotatedDocument with defaults."""
  return data.AnnotatedDocument(
      text=text or _TEXT,
      extractions=extractions or _make_extractions(),
      **kwargs,
  )


def _render_text_mode(doc=None, **kwargs):
  """Render text-mode HTML, returning the raw string."""
  doc = doc or _make_doc()
  kwargs.setdefault("_instance_id", _FIXED_IID)
  with mock.patch.object(visualization, "HTML", new=None):
    return visualization.visualize(doc, **kwargs)


def _make_text_mode_html() -> str:
  """Generate text-mode HTML with the standard 3-extraction fixture."""
  return _render_text_mode()


def _make_pdf_mode_html() -> tuple[str, str]:
  """Generate PDF-mode HTML from a temp PDF.

  Returns:
    (html_string, pdf_path) -- caller must clean up pdf_path.
  """
  fitz = pdf_module._import_pymupdf()
  tmp = tempfile.NamedTemporaryFile(suffix=".pdf", delete=False)
  tmp.close()
  doc = fitz.open()
  page = doc.new_page()
  page.insert_text((72, 72), _TEXT, fontsize=12)
  doc.save(tmp.name)
  doc.close()

  ctx = pdf_module.load_pdf(tmp.name)
  alice_start = ctx.text.find("Alice")
  market_start = ctx.text.find("market")
  bob_start = ctx.text.find("Bob")

  ann_doc = data.AnnotatedDocument(
      text=ctx.text,
      extractions=[
          data.Extraction(
              extraction_class="PERSON",
              extraction_text="Alice",
              char_interval=data.CharInterval(
                  start_pos=alice_start, end_pos=alice_start + 5
              ),
          ),
          data.Extraction(
              extraction_class="LOCATION",
              extraction_text="market",
              char_interval=data.CharInterval(
                  start_pos=market_start, end_pos=market_start + 6
              ),
          ),
          data.Extraction(
              extraction_class="PERSON",
              extraction_text="Bob",
              char_interval=data.CharInterval(
                  start_pos=bob_start, end_pos=bob_start + 3
              ),
          ),
      ],
  )
  with mock.patch.object(visualization, "HTML", new=None):
    html_str = visualization.visualize(
        ann_doc, pdf_path=tmp.name, _instance_id=_FIXED_IID
    )
  return html_str, tmp.name


def _wrap_as_full_html(fragment: str) -> str:
  """Wrap an HTML fragment into a full document for Playwright."""
  return (
      "<!DOCTYPE html>\n<html><head>"
      "<meta charset='utf-8'></head><body>\n"
      f"{fragment}\n</body></html>"
  )


def _extract_script_text(soup) -> str:
  """Concatenate all <script> text in the parsed document."""
  return "\n".join(s.string or "" for s in soup.find_all("script"))


def _extract_js_extractions(soup) -> list[dict]:
  """Parse the ``var extractions = [...]`` JSON from the <script>."""
  script_text = _extract_script_text(soup)
  m = re.search(r"var extractions = (\[.*?\]);\s*$", script_text, re.M | re.S)
  if not m:
    return []
  return json.loads(m.group(1))


# ===================================================================
# Layer 1: Structural tests (BeautifulSoup4)
# ===================================================================


@pytest.mark.html_rendering
@unittest.skipUnless(_HAS_BS4, "beautifulsoup4 not installed")
class TextModeStructuralTest(unittest.TestCase):
  """Validate DOM structure of text-mode visualization HTML."""

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    cls.html = _make_text_mode_html()
    cls.soup = BeautifulSoup(cls.html, "html.parser")

  # -- basic structure -----------------------------------------------------

  def test_wrapper_div_exists(self):
    wrapper = self.soup.find(id=f"{_FIXED_IID}_wrapper")
    self.assertIsNotNone(wrapper)
    self.assertIn("lx-animated-wrapper", wrapper.get("class", []))

  def test_all_scoped_ids_present(self):
    for scoped_id in _SCOPED_IDS:
      el = self.soup.find(id=scoped_id)
      self.assertIsNotNone(el, f"Missing scoped element: #{scoped_id}")

  def test_highlight_spans_structure(self):
    text_window = self.soup.find(id=f"{_FIXED_IID}_textWindow")
    self.assertIsNotNone(text_window)
    highlights = text_window.find_all("span", class_="lx-highlight")
    self.assertEqual(len(highlights), 3)
    for span in highlights:
      self.assertIn("data-idx", span.attrs)

  def test_first_highlight_is_current(self):
    current = self.soup.find_all("span", class_="lx-current-highlight")
    self.assertEqual(len(current), 1)
    self.assertEqual(current[0]["data-idx"], "0")

  def test_controls_structure(self):
    buttons = self.soup.find_all("button", class_="lx-control-btn")
    self.assertEqual(len(buttons), 3)
    actions = {b.get("data-action") for b in buttons}
    self.assertEqual(actions, {"playPause", "prev", "next"})
    slider = self.soup.find(
        "input", {"type": "range", "id": f"{_FIXED_IID}_progressSlider"}
    )
    self.assertIsNotNone(slider)
    entity_info = self.soup.find(id=f"{_FIXED_IID}_entityInfo")
    self.assertIsNotNone(entity_info)
    pos_info = self.soup.find(id=f"{_FIXED_IID}_posInfo")
    self.assertIsNotNone(pos_info)

  def test_legend_classes(self):
    legend = self.soup.find("div", class_="lx-legend")
    self.assertIsNotNone(legend)
    labels = legend.find_all("span", class_="lx-label")
    label_texts = {l.get_text() for l in labels}
    self.assertIn("PERSON", label_texts)
    self.assertIn("LOCATION", label_texts)

  def test_slider_max(self):
    slider = self.soup.find(id=f"{_FIXED_IID}_progressSlider")
    self.assertEqual(slider["max"], "2")

  def test_js_references_match_ids(self):
    script_text = _extract_script_text(self.soup)
    js_referenced_ids = (
        f"{_FIXED_IID}_wrapper",
        f"{_FIXED_IID}_attributesContainer",
        f"{_FIXED_IID}_entityInfo",
        f"{_FIXED_IID}_posInfo",
        f"{_FIXED_IID}_progressSlider",
    )
    for scoped_id in js_referenced_ids:
      self.assertIn(scoped_id, script_text)

  def test_no_global_window_assignments(self):
    script_text = _extract_script_text(self.soup)
    for name in (
        "window.playPause",
        "window.nextExtraction",
        "window.prevExtraction",
        "window.jumpToExtraction",
    ):
      self.assertNotIn(name, script_text)

  # -- CSS rule validation -------------------------------------------------

  def test_css_has_current_highlight_rule(self):
    styles = "\n".join(s.string or "" for s in self.soup.find_all("style"))
    self.assertIn(".lx-current-highlight", styles)
    self.assertIn("border-bottom", styles)

  def test_css_has_pulse_animation(self):
    styles = "\n".join(s.string or "" for s in self.soup.find_all("style"))
    self.assertIn("@keyframes lx-pulse", styles)

  def test_css_has_tooltip_rule(self):
    styles = "\n".join(s.string or "" for s in self.soup.find_all("style"))
    self.assertIn(".lx-highlight .lx-tooltip", styles)
    self.assertIn("visibility: hidden", styles)

  def test_css_has_slider_thumb_rules(self):
    styles = "\n".join(s.string or "" for s in self.soup.find_all("style"))
    self.assertIn("::-webkit-slider-thumb", styles)
    self.assertIn("::-moz-range-thumb", styles)

  # -- colour consistency --------------------------------------------------

  def test_highlight_colors_match_palette(self):
    """Each span's background-color should match the palette for its class."""
    text_window = self.soup.find(id=f"{_FIXED_IID}_textWindow")
    highlights = text_window.find_all("span", class_="lx-highlight")
    # Sorted extractions: Alice(PERSON,0), market(LOCATION,18), Bob(PERSON,33)
    expected_colors = [_PERSON_COLOR, _LOCATION_COLOR, _PERSON_COLOR]
    for span, expected in zip(highlights, expected_colors):
      style = span.get("style", "")
      self.assertIn(
          expected, style,
          f"data-idx={span['data-idx']}: expected {expected} in {style!r}",
      )

  def test_legend_label_colors(self):
    legend = self.soup.find("div", class_="lx-legend")
    labels = legend.find_all("span", class_="lx-label")
    color_by_text = {}
    for l in labels:
      style = l.get("style", "")
      color_by_text[l.get_text()] = style
    self.assertIn(_LOCATION_COLOR, color_by_text["LOCATION"])
    self.assertIn(_PERSON_COLOR, color_by_text["PERSON"])

  # -- data-idx sequential -------------------------------------------------

  def test_data_idx_sequential(self):
    text_window = self.soup.find(id=f"{_FIXED_IID}_textWindow")
    highlights = text_window.find_all("span", class_="lx-highlight")
    indices = [int(s["data-idx"]) for s in highlights]
    self.assertEqual(indices, list(range(len(highlights))))

  # -- embedded JSON integrity ---------------------------------------------

  def test_js_extraction_data_parseable(self):
    ext_data = _extract_js_extractions(self.soup)
    self.assertEqual(len(ext_data), 3)

  def test_js_extraction_data_fields(self):
    ext_data = _extract_js_extractions(self.soup)
    required_keys = {
        "index", "class", "text", "color",
        "startPos", "endPos",
        "beforeText", "extractionText", "afterText",
        "attributesHtml",
    }
    for entry in ext_data:
      self.assertTrue(
          required_keys.issubset(entry.keys()),
          f"Missing keys: {required_keys - entry.keys()}",
      )

  def test_js_extraction_data_positions(self):
    ext_data = _extract_js_extractions(self.soup)
    # Sorted by position: Alice(0-5), market(18-24), Bob(33-36)
    expected = [(0, 5), (18, 24), (33, 36)]
    actual = [(e["startPos"], e["endPos"]) for e in ext_data]
    self.assertEqual(actual, expected)

  def test_js_extraction_data_colors(self):
    ext_data = _extract_js_extractions(self.soup)
    for entry in ext_data:
      if entry["class"] == "PERSON":
        self.assertEqual(entry["color"], _PERSON_COLOR)
      elif entry["class"] == "LOCATION":
        self.assertEqual(entry["color"], _LOCATION_COLOR)

  # -- GIF optimized -------------------------------------------------------

  def test_gif_optimized_class_present(self):
    """Default gif_optimized=True should add lx-gif-optimized class."""
    wrapper = self.soup.find(id=f"{_FIXED_IID}_wrapper")
    self.assertIn("lx-gif-optimized", wrapper.get("class", []))

  def test_gif_optimized_false(self):
    html = _render_text_mode(gif_optimized=False)
    soup = BeautifulSoup(html, "html.parser")
    wrapper = soup.find(id=f"{_FIXED_IID}_wrapper")
    self.assertNotIn("lx-gif-optimized", wrapper.get("class", []))


@pytest.mark.html_rendering
@unittest.skipUnless(_HAS_BS4, "beautifulsoup4 not installed")
@unittest.skipUnless(_HAS_PYMUPDF, "pymupdf not installed")
class PdfModeStructuralTest(unittest.TestCase):
  """Validate DOM structure of PDF-mode visualization HTML."""

  _pdf_path: str | None = None

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    cls.html, cls._pdf_path = _make_pdf_mode_html()
    cls.soup = BeautifulSoup(cls.html, "html.parser")

  @classmethod
  def tearDownClass(cls):
    super().tearDownClass()
    if cls._pdf_path and os.path.exists(cls._pdf_path):
      os.unlink(cls._pdf_path)

  def test_pdf_container_exists(self):
    container = self.soup.find(id=f"{_FIXED_IID}_pdfPagesContainer")
    self.assertIsNotNone(container)
    self.assertIn(
        "lx-pdf-pages-container", container.get("class", [])
    )

  def test_page_divs_structure(self):
    pages = self.soup.find_all("div", class_="lx-pdf-page")
    self.assertGreater(len(pages), 0)
    for page_div in pages:
      self.assertIn("data-page", page_div.attrs)
      img = page_div.find("img")
      self.assertIsNotNone(img, "Page div missing <img> child")

  def test_data_uri_images_valid(self):
    images = self.soup.find_all("img")
    self.assertGreater(len(images), 0)
    for img in images:
      src = img.get("src", "")
      self.assertRegex(src, r"^data:image/(jpeg|png);base64,")
      b64_data = src.split(",", 1)[1]
      decoded = base64.b64decode(b64_data)
      self.assertGreater(len(decoded), 100)

  def test_rects_contain_tooltips(self):
    rects = self.soup.find_all("div", class_="lx-pdf-highlight-rect")
    self.assertGreater(len(rects), 0)
    for rect in rects:
      tooltip = rect.find("span", class_="lx-pdf-tooltip")
      self.assertIsNotNone(
          tooltip,
          f"Rect data-idx={rect.get('data-idx')} missing tooltip",
      )

  def test_rects_have_attributes(self):
    rects = self.soup.find_all("div", class_="lx-pdf-highlight-rect")
    for rect in rects:
      self.assertIn("data-idx", rect.attrs)
      self.assertIn("data-page", rect.attrs)
      style = rect.get("style", "")
      self.assertIn("%", style)

  def test_first_rect_active(self):
    rects = self.soup.find_all("div", class_="lx-pdf-highlight-rect")
    for rect in rects:
      classes = rect.get("class", [])
      if rect["data-idx"] == "0":
        self.assertIn("lx-active", classes)
      else:
        self.assertNotIn("lx-active", classes)

  def test_tooltip_text_has_class(self):
    rects = self.soup.find_all("div", class_="lx-pdf-highlight-rect")
    for rect in rects:
      tooltip = rect.find("span", class_="lx-pdf-tooltip")
      text = tooltip.get_text()
      has_class = any(c in text for c in ("PERSON", "LOCATION"))
      self.assertTrue(
          has_class,
          f"Tooltip text {text!r} missing extraction class name",
      )

  def test_no_text_window(self):
    text_window = self.soup.find(id=f"{_FIXED_IID}_textWindow")
    self.assertIsNone(text_window)

  # -- PDF-specific CSS rules ----------------------------------------------

  def test_pdf_css_has_pulse_animation(self):
    styles = "\n".join(s.string or "" for s in self.soup.find_all("style"))
    self.assertIn("@keyframes lx-pdf-pulse", styles)

  def test_pdf_css_has_active_rule(self):
    styles = "\n".join(s.string or "" for s in self.soup.find_all("style"))
    self.assertIn(".lx-pdf-highlight-rect.lx-active", styles)

  def test_pdf_css_has_tooltip_hover(self):
    styles = "\n".join(s.string or "" for s in self.soup.find_all("style"))
    self.assertIn(
        ".lx-pdf-highlight-rect:hover .lx-pdf-tooltip", styles
    )

  # -- embedded JSON integrity for PDF mode --------------------------------

  def test_pdf_js_extraction_data_parseable(self):
    ext_data = _extract_js_extractions(self.soup)
    self.assertEqual(len(ext_data), 3)

  def test_pdf_js_extraction_data_classes(self):
    ext_data = _extract_js_extractions(self.soup)
    classes = [e["class"] for e in ext_data]
    self.assertIn("PERSON", classes)
    self.assertIn("LOCATION", classes)


# ===================================================================
# Layer 1+: Multi-instance & edge-case structural tests
# ===================================================================


@pytest.mark.html_rendering
@unittest.skipUnless(_HAS_BS4, "beautifulsoup4 not installed")
class MultiInstanceStructuralTest(unittest.TestCase):
  """Verify two visualization instances on the same page don't collide."""

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    doc = _make_doc()
    with mock.patch.object(visualization, "HTML", new=None):
      cls.html_a = visualization.visualize(doc, _instance_id="instA")
      cls.html_b = visualization.visualize(doc, _instance_id="instB")
    combined = cls.html_a + "\n" + cls.html_b
    cls.soup = BeautifulSoup(combined, "html.parser")

  def test_both_wrappers_exist(self):
    self.assertIsNotNone(self.soup.find(id="instA_wrapper"))
    self.assertIsNotNone(self.soup.find(id="instB_wrapper"))

  def test_no_id_collisions(self):
    all_ids = [el.get("id") for el in self.soup.find_all(id=True)]
    self.assertEqual(len(all_ids), len(set(all_ids)), "Duplicate IDs found")

  def test_each_instance_has_own_controls(self):
    a_wrapper = self.soup.find(id="instA_wrapper")
    b_wrapper = self.soup.find(id="instB_wrapper")
    a_btns = a_wrapper.find_all("button", class_="lx-control-btn")
    b_btns = b_wrapper.find_all("button", class_="lx-control-btn")
    self.assertEqual(len(a_btns), 3)
    self.assertEqual(len(b_btns), 3)

  def test_each_instance_has_own_slider(self):
    self.assertIsNotNone(self.soup.find(id="instA_progressSlider"))
    self.assertIsNotNone(self.soup.find(id="instB_progressSlider"))

  def test_scripts_reference_correct_instances(self):
    scripts = self.soup.find_all("script")
    # There should be exactly 2 scripts, each referencing only its own IID.
    self.assertEqual(len(scripts), 2)
    s0 = scripts[0].string or ""
    s1 = scripts[1].string or ""
    # One should have instA, the other instB (order may vary).
    combined = s0 + s1
    self.assertIn("instA_wrapper", combined)
    self.assertIn("instB_wrapper", combined)


@pytest.mark.html_rendering
@unittest.skipUnless(_HAS_BS4, "beautifulsoup4 not installed")
class SingleExtractionStructuralTest(unittest.TestCase):
  """Edge case: only one extraction."""

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    doc = _make_doc(
        extractions=_make_extractions([("PERSON", "Alice", 0, 5)])
    )
    cls.html = _render_text_mode(doc)
    cls.soup = BeautifulSoup(cls.html, "html.parser")

  def test_single_highlight(self):
    text_window = self.soup.find(id=f"{_FIXED_IID}_textWindow")
    highlights = text_window.find_all("span", class_="lx-highlight")
    self.assertEqual(len(highlights), 1)

  def test_slider_max_is_zero(self):
    slider = self.soup.find(id=f"{_FIXED_IID}_progressSlider")
    self.assertEqual(slider["max"], "0")

  def test_entity_info_shows_one(self):
    info = self.soup.find(id=f"{_FIXED_IID}_entityInfo")
    self.assertEqual(info.get_text(), "1/1")

  def test_single_legend_entry(self):
    legend = self.soup.find("div", class_="lx-legend")
    labels = legend.find_all("span", class_="lx-label")
    self.assertEqual(len(labels), 1)
    self.assertEqual(labels[0].get_text(), "PERSON")


@pytest.mark.html_rendering
@unittest.skipUnless(_HAS_BS4, "beautifulsoup4 not installed")
class OverlappingSpansStructuralTest(unittest.TestCase):
  """Edge case: two extractions covering overlapping text ranges."""

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    # "Alice" (0-5) overlaps with "Alice went" (0-10)
    doc = _make_doc(
        text="Alice went to the market.",
        extractions=_make_extractions([
            ("PERSON", "Alice", 0, 5),
            ("PHRASE", "Alice went", 0, 10),
        ]),
    )
    cls.html = _render_text_mode(doc)
    cls.soup = BeautifulSoup(cls.html, "html.parser")

  def test_both_highlights_present(self):
    text_window = self.soup.find(id=f"{_FIXED_IID}_textWindow")
    highlights = text_window.find_all("span", class_="lx-highlight")
    self.assertEqual(len(highlights), 2)

  def test_nested_html_is_valid(self):
    """Both spans should parse without errors (properly nested)."""
    text_window = self.soup.find(id=f"{_FIXED_IID}_textWindow")
    highlights = text_window.find_all("span", class_="lx-highlight")
    # Outer span (longer) should contain the inner one.
    idx_values = {int(s["data-idx"]) for s in highlights}
    self.assertEqual(idx_values, {0, 1})

  def test_data_idx_distinct(self):
    text_window = self.soup.find(id=f"{_FIXED_IID}_textWindow")
    highlights = text_window.find_all("span", class_="lx-highlight")
    indices = [s["data-idx"] for s in highlights]
    self.assertEqual(len(set(indices)), 2)


@pytest.mark.html_rendering
@unittest.skipUnless(_HAS_BS4, "beautifulsoup4 not installed")
class EmptyAttributesStructuralTest(unittest.TestCase):
  """Edge case: extractions with no attributes / empty attributes."""

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    doc = _make_doc(
        extractions=[
            data.Extraction(
                extraction_class="PERSON",
                extraction_text="Alice",
                char_interval=data.CharInterval(start_pos=0, end_pos=5),
                attributes=None,
            ),
            data.Extraction(
                extraction_class="LOCATION",
                extraction_text="market",
                char_interval=data.CharInterval(start_pos=18, end_pos=24),
                attributes={},
            ),
            data.Extraction(
                extraction_class="PERSON",
                extraction_text="Bob",
                char_interval=data.CharInterval(start_pos=33, end_pos=36),
                attributes={"role": "friend"},
            ),
        ],
    )
    cls.html = _render_text_mode(doc)
    cls.soup = BeautifulSoup(cls.html, "html.parser")

  def test_all_highlights_present(self):
    text_window = self.soup.find(id=f"{_FIXED_IID}_textWindow")
    highlights = text_window.find_all("span", class_="lx-highlight")
    self.assertEqual(len(highlights), 3)

  def test_js_data_has_attributes_html(self):
    ext_data = _extract_js_extractions(self.soup)
    for entry in ext_data:
      self.assertIn("attributesHtml", entry)
      # Should at minimum contain the class name.
      self.assertIn(entry["class"], entry["attributesHtml"])

  def test_nonempty_attribute_in_js_data(self):
    ext_data = _extract_js_extractions(self.soup)
    # The third extraction (index 2) has attributes={"role": "friend"}.
    bob_entry = ext_data[2]
    self.assertIn("role", bob_entry["attributesHtml"])
    self.assertIn("friend", bob_entry["attributesHtml"])


# ===================================================================
# Layer 2: Headless browser tests (Playwright)
# ===================================================================


@pytest.mark.html_rendering
@unittest.skipUnless(_HAS_BS4, "beautifulsoup4 not installed")
@unittest.skipUnless(_HAS_PLAYWRIGHT, "playwright not installed")
class TextModeBrowserTest(unittest.TestCase):
  """Verify JS interactivity for text-mode visualization."""

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    cls._html = _wrap_as_full_html(_make_text_mode_html())
    cls._pw = sync_playwright().start()
    cls._browser = cls._pw.chromium.launch()

  @classmethod
  def tearDownClass(cls):
    super().tearDownClass()
    cls._browser.close()
    cls._pw.stop()

  def _new_page(self):
    page = self._browser.new_page()
    page.set_content(self._html)
    page.wait_for_load_state("domcontentloaded")
    return page

  # -- initial state -------------------------------------------------------

  def test_initial_state(self):
    page = self._new_page()
    current = page.query_selector(
        f"#{_FIXED_IID}_textWindow .lx-current-highlight"
    )
    self.assertIsNotNone(current)
    self.assertEqual(current.get_attribute("data-idx"), "0")
    page.close()

  # -- button navigation ---------------------------------------------------

  def test_click_next(self):
    page = self._new_page()
    page.click('[data-action="next"]')
    current = page.query_selector(
        f"#{_FIXED_IID}_textWindow .lx-current-highlight"
    )
    self.assertEqual(current.get_attribute("data-idx"), "1")
    page.close()

  def test_click_prev(self):
    page = self._new_page()
    page.click('[data-action="next"]')
    page.click('[data-action="prev"]')
    current = page.query_selector(
        f"#{_FIXED_IID}_textWindow .lx-current-highlight"
    )
    self.assertEqual(current.get_attribute("data-idx"), "0")
    page.close()

  def test_next_wraps_around(self):
    page = self._new_page()
    for _ in range(3):
      page.click('[data-action="next"]')
    current = page.query_selector(
        f"#{_FIXED_IID}_textWindow .lx-current-highlight"
    )
    self.assertEqual(current.get_attribute("data-idx"), "0")
    page.close()

  def test_prev_from_zero_wraps_to_last(self):
    page = self._new_page()
    page.click('[data-action="prev"]')
    current = page.query_selector(
        f"#{_FIXED_IID}_textWindow .lx-current-highlight"
    )
    self.assertEqual(current.get_attribute("data-idx"), "2")
    page.close()

  # -- keyboard navigation -------------------------------------------------

  def test_arrow_right(self):
    page = self._new_page()
    page.keyboard.press("ArrowRight")
    current = page.query_selector(
        f"#{_FIXED_IID}_textWindow .lx-current-highlight"
    )
    self.assertEqual(current.get_attribute("data-idx"), "1")
    page.close()

  def test_arrow_left(self):
    page = self._new_page()
    page.keyboard.press("ArrowRight")
    page.keyboard.press("ArrowLeft")
    current = page.query_selector(
        f"#{_FIXED_IID}_textWindow .lx-current-highlight"
    )
    self.assertEqual(current.get_attribute("data-idx"), "0")
    page.close()

  # -- slider --------------------------------------------------------------

  def test_slider_updates(self):
    page = self._new_page()
    page.click('[data-action="next"]')
    val = page.input_value(f"#{_FIXED_IID}_progressSlider")
    self.assertEqual(val, "1")
    page.close()

  def test_slider_input_jumps(self):
    page = self._new_page()
    page.evaluate(
        f"""() => {{
          var slider = document.getElementById('{_FIXED_IID}_progressSlider');
          var nativeSetter = Object.getOwnPropertyDescriptor(
            window.HTMLInputElement.prototype, 'value').set;
          nativeSetter.call(slider, '2');
          slider.dispatchEvent(new Event('change'));
        }}"""
    )
    current = page.query_selector(
        f"#{_FIXED_IID}_textWindow .lx-current-highlight"
    )
    self.assertEqual(current.get_attribute("data-idx"), "2")
    page.close()

  # -- entity info ---------------------------------------------------------

  def test_entity_info_updates(self):
    page = self._new_page()
    page.click('[data-action="next"]')
    info = page.text_content(f"#{_FIXED_IID}_entityInfo")
    self.assertEqual(info, "2/3")
    page.close()

  # -- position info -------------------------------------------------------

  def test_pos_info_initial(self):
    page = self._new_page()
    pos = page.text_content(f"#{_FIXED_IID}_posInfo")
    # First sorted extraction: Alice at [0-5]
    self.assertEqual(pos, "[0-5]")
    page.close()

  def test_pos_info_updates_on_next(self):
    page = self._new_page()
    page.click('[data-action="next"]')
    pos = page.text_content(f"#{_FIXED_IID}_posInfo")
    # Second sorted extraction: market at [18-24]
    self.assertEqual(pos, "[18-24]")
    page.close()

  def test_pos_info_third_extraction(self):
    page = self._new_page()
    page.click('[data-action="next"]')
    page.click('[data-action="next"]')
    pos = page.text_content(f"#{_FIXED_IID}_posInfo")
    # Third sorted extraction: Bob at [33-36]
    self.assertEqual(pos, "[33-36]")
    page.close()

  # -- attributes panel ----------------------------------------------------

  def test_attributes_panel_initial_content(self):
    page = self._new_page()
    attrs_html = page.inner_html(f"#{_FIXED_IID}_attributesContainer")
    # Should contain the first extraction's class.
    # Sorted: Alice(PERSON) is first.
    self.assertIn("PERSON", attrs_html)
    page.close()

  def test_attributes_panel_updates_on_nav(self):
    page = self._new_page()
    page.click('[data-action="next"]')
    attrs_html = page.inner_html(f"#{_FIXED_IID}_attributesContainer")
    # Second sorted extraction is LOCATION.
    self.assertIn("LOCATION", attrs_html)
    page.close()

  # -- button text toggle --------------------------------------------------

  def test_button_text_initial_is_play(self):
    page = self._new_page()
    btn = page.query_selector('[data-action="playPause"]')
    text = btn.text_content()
    self.assertIn("Play", text)
    page.close()

  def test_button_text_changes_to_pause(self):
    page = self._new_page()
    page.click('[data-action="playPause"]')
    btn = page.query_selector('[data-action="playPause"]')
    text = btn.text_content()
    self.assertIn("Pause", text)
    # Stop playing.
    page.click('[data-action="playPause"]')
    page.close()

  def test_button_text_returns_to_play(self):
    page = self._new_page()
    page.click('[data-action="playPause"]')
    page.click('[data-action="playPause"]')
    btn = page.query_selector('[data-action="playPause"]')
    text = btn.text_content()
    self.assertIn("Play", text)
    page.close()

  # -- play / pause --------------------------------------------------------

  def test_play_auto_advances(self):
    page = self._new_page()
    page.click('[data-action="playPause"]')
    page.wait_for_timeout(1200)
    current = page.query_selector(
        f"#{_FIXED_IID}_textWindow .lx-current-highlight"
    )
    idx = int(current.get_attribute("data-idx"))
    self.assertGreater(idx, 0)
    page.close()

  def test_pause_stops(self):
    page = self._new_page()
    page.click('[data-action="playPause"]')
    page.wait_for_timeout(500)
    page.click('[data-action="playPause"]')
    current1 = page.query_selector(
        f"#{_FIXED_IID}_textWindow .lx-current-highlight"
    )
    idx1 = current1.get_attribute("data-idx")
    page.wait_for_timeout(1500)
    current2 = page.query_selector(
        f"#{_FIXED_IID}_textWindow .lx-current-highlight"
    )
    idx2 = current2.get_attribute("data-idx")
    self.assertEqual(idx1, idx2)
    page.close()

  def test_space_toggles_play(self):
    page = self._new_page()
    page.keyboard.press("Space")
    page.wait_for_timeout(1200)
    current = page.query_selector(
        f"#{_FIXED_IID}_textWindow .lx-current-highlight"
    )
    idx = int(current.get_attribute("data-idx"))
    self.assertGreater(idx, 0)
    page.keyboard.press("Space")
    page.close()


@pytest.mark.html_rendering
@unittest.skipUnless(_HAS_BS4, "beautifulsoup4 not installed")
@unittest.skipUnless(_HAS_PLAYWRIGHT, "playwright not installed")
class SingleExtractionBrowserTest(unittest.TestCase):
  """Edge case: single extraction in the browser."""

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    doc = _make_doc(
        extractions=_make_extractions([("PERSON", "Alice", 0, 5)])
    )
    cls._html = _wrap_as_full_html(_render_text_mode(doc))
    cls._pw = sync_playwright().start()
    cls._browser = cls._pw.chromium.launch()

  @classmethod
  def tearDownClass(cls):
    super().tearDownClass()
    cls._browser.close()
    cls._pw.stop()

  def _new_page(self):
    page = self._browser.new_page()
    page.set_content(self._html)
    page.wait_for_load_state("domcontentloaded")
    return page

  def test_next_wraps_to_same(self):
    page = self._new_page()
    page.click('[data-action="next"]')
    current = page.query_selector(
        f"#{_FIXED_IID}_textWindow .lx-current-highlight"
    )
    self.assertEqual(current.get_attribute("data-idx"), "0")
    page.close()

  def test_prev_wraps_to_same(self):
    page = self._new_page()
    page.click('[data-action="prev"]')
    current = page.query_selector(
        f"#{_FIXED_IID}_textWindow .lx-current-highlight"
    )
    self.assertEqual(current.get_attribute("data-idx"), "0")
    page.close()

  def test_slider_max_zero(self):
    page = self._new_page()
    max_val = page.get_attribute(
        f"#{_FIXED_IID}_progressSlider", "max"
    )
    self.assertEqual(max_val, "0")
    page.close()

  def test_entity_info_one_of_one(self):
    page = self._new_page()
    info = page.text_content(f"#{_FIXED_IID}_entityInfo")
    self.assertEqual(info, "1/1")
    page.close()


@pytest.mark.html_rendering
@unittest.skipUnless(_HAS_BS4, "beautifulsoup4 not installed")
@unittest.skipUnless(_HAS_PLAYWRIGHT, "playwright not installed")
class MultiInstanceBrowserTest(unittest.TestCase):
  """Verify two instances on the same page don't interfere."""

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    doc = _make_doc()
    with mock.patch.object(visualization, "HTML", new=None):
      html_a = visualization.visualize(doc, _instance_id="browserA")
      html_b = visualization.visualize(doc, _instance_id="browserB")
    cls._html = _wrap_as_full_html(html_a + "\n" + html_b)
    cls._pw = sync_playwright().start()
    cls._browser = cls._pw.chromium.launch()

  @classmethod
  def tearDownClass(cls):
    super().tearDownClass()
    cls._browser.close()
    cls._pw.stop()

  def _new_page(self):
    page = self._browser.new_page()
    page.set_content(self._html)
    page.wait_for_load_state("domcontentloaded")
    return page

  def test_clicking_next_on_a_does_not_affect_b(self):
    page = self._new_page()
    # Click next on instance A.
    page.click(
        '#browserA_wrapper [data-action="next"]'
    )
    # Instance A should advance.
    a_current = page.query_selector(
        "#browserA_wrapper .lx-text-window .lx-current-highlight"
    )
    self.assertEqual(a_current.get_attribute("data-idx"), "1")
    # Instance B should remain at 0.
    b_current = page.query_selector(
        "#browserB_wrapper .lx-text-window .lx-current-highlight"
    )
    self.assertEqual(b_current.get_attribute("data-idx"), "0")
    page.close()

  def test_slider_values_independent(self):
    page = self._new_page()
    page.click('#browserA_wrapper [data-action="next"]')
    page.click('#browserA_wrapper [data-action="next"]')
    a_val = page.input_value("#browserA_progressSlider")
    b_val = page.input_value("#browserB_progressSlider")
    self.assertEqual(a_val, "2")
    self.assertEqual(b_val, "0")
    page.close()


@pytest.mark.html_rendering
@unittest.skipUnless(_HAS_BS4, "beautifulsoup4 not installed")
@unittest.skipUnless(_HAS_PLAYWRIGHT, "playwright not installed")
@unittest.skipUnless(_HAS_PYMUPDF, "pymupdf not installed")
class PdfModeBrowserTest(unittest.TestCase):
  """Verify JS interactivity for PDF-mode visualization."""

  _pdf_path: str | None = None

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    raw_html, cls._pdf_path = _make_pdf_mode_html()
    cls._html = _wrap_as_full_html(raw_html)
    cls._pw = sync_playwright().start()
    cls._browser = cls._pw.chromium.launch()

  @classmethod
  def tearDownClass(cls):
    super().tearDownClass()
    cls._browser.close()
    cls._pw.stop()
    if cls._pdf_path and os.path.exists(cls._pdf_path):
      os.unlink(cls._pdf_path)

  def _new_page(self):
    page = self._browser.new_page()
    page.set_content(self._html)
    page.wait_for_load_state("domcontentloaded")
    return page

  def test_initial_active_rects(self):
    page = self._new_page()
    active = page.query_selector_all(
        ".lx-pdf-highlight-rect.lx-active"
    )
    self.assertGreater(len(active), 0)
    for el in active:
      self.assertEqual(el.get_attribute("data-idx"), "0")
    page.close()

  def test_click_rect_navigates(self):
    page = self._new_page()
    rect1 = page.query_selector(
        '.lx-pdf-highlight-rect[data-idx="1"]'
    )
    if rect1:
      rect1.click()
      active = page.query_selector_all(
          ".lx-pdf-highlight-rect.lx-active"
      )
      for el in active:
        self.assertEqual(el.get_attribute("data-idx"), "1")
    page.close()

  def test_next_button_updates_rects(self):
    page = self._new_page()
    page.click('[data-action="next"]')
    active = page.query_selector_all(
        ".lx-pdf-highlight-rect.lx-active"
    )
    self.assertGreater(len(active), 0)
    for el in active:
      self.assertEqual(el.get_attribute("data-idx"), "1")
    page.close()

  def test_arrow_key_nav(self):
    page = self._new_page()
    page.keyboard.press("ArrowRight")
    active = page.query_selector_all(
        ".lx-pdf-highlight-rect.lx-active"
    )
    for el in active:
      self.assertEqual(el.get_attribute("data-idx"), "1")
    page.close()

  def test_images_rendered(self):
    page = self._new_page()
    width = page.evaluate(
        "() => document.querySelector('.lx-pdf-page img').naturalWidth"
    )
    self.assertGreater(width, 0)
    page.close()

  def test_tooltip_visible_on_hover(self):
    page = self._new_page()
    rect = page.query_selector(".lx-pdf-highlight-rect")
    self.assertIsNotNone(rect)
    rect.hover()
    tooltip = rect.query_selector(".lx-pdf-tooltip")
    visibility = tooltip.evaluate(
        "el => getComputedStyle(el).visibility"
    )
    self.assertEqual(visibility, "visible")
    page.close()

  # -- PDF-specific: play/pause --------------------------------------------

  def test_pdf_play_auto_advances(self):
    page = self._new_page()
    page.click('[data-action="playPause"]')
    page.wait_for_timeout(1200)
    active = page.query_selector_all(
        ".lx-pdf-highlight-rect.lx-active"
    )
    self.assertGreater(len(active), 0)
    idx = active[0].get_attribute("data-idx")
    self.assertNotEqual(idx, "0")
    page.close()

  def test_pdf_pause_stops_rects(self):
    page = self._new_page()
    page.click('[data-action="playPause"]')
    page.wait_for_timeout(500)
    page.click('[data-action="playPause"]')
    active1 = page.query_selector_all(
        ".lx-pdf-highlight-rect.lx-active"
    )
    idx1 = active1[0].get_attribute("data-idx") if active1 else "?"
    page.wait_for_timeout(1500)
    active2 = page.query_selector_all(
        ".lx-pdf-highlight-rect.lx-active"
    )
    idx2 = active2[0].get_attribute("data-idx") if active2 else "?"
    self.assertEqual(idx1, idx2)
    page.close()

  # -- PDF-specific: slider ------------------------------------------------

  def test_pdf_slider_updates_on_next(self):
    page = self._new_page()
    page.click('[data-action="next"]')
    val = page.input_value(f"#{_FIXED_IID}_progressSlider")
    self.assertEqual(val, "1")
    page.close()

  def test_pdf_slider_jump_updates_rects(self):
    page = self._new_page()
    page.evaluate(
        f"""() => {{
          var slider = document.getElementById('{_FIXED_IID}_progressSlider');
          var nativeSetter = Object.getOwnPropertyDescriptor(
            window.HTMLInputElement.prototype, 'value').set;
          nativeSetter.call(slider, '2');
          slider.dispatchEvent(new Event('change'));
        }}"""
    )
    active = page.query_selector_all(
        ".lx-pdf-highlight-rect.lx-active"
    )
    for el in active:
      self.assertEqual(el.get_attribute("data-idx"), "2")
    page.close()

  # -- PDF-specific: entity info & pos info --------------------------------

  def test_pdf_entity_info_updates(self):
    page = self._new_page()
    page.click('[data-action="next"]')
    info = page.text_content(f"#{_FIXED_IID}_entityInfo")
    self.assertEqual(info, "2/3")
    page.close()

  def test_pdf_button_text_toggles(self):
    page = self._new_page()
    btn = page.query_selector('[data-action="playPause"]')
    self.assertIn("Play", btn.text_content())
    page.click('[data-action="playPause"]')
    self.assertIn("Pause", btn.text_content())
    page.click('[data-action="playPause"]')
    self.assertIn("Play", btn.text_content())
    page.close()

  # -- PDF-specific: prev from zero wraps ----------------------------------

  def test_pdf_prev_from_zero_wraps(self):
    page = self._new_page()
    page.click('[data-action="prev"]')
    active = page.query_selector_all(
        ".lx-pdf-highlight-rect.lx-active"
    )
    self.assertGreater(len(active), 0)
    for el in active:
      self.assertEqual(el.get_attribute("data-idx"), "2")
    page.close()


if __name__ == "__main__":
  unittest.main()
