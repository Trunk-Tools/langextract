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

"""Tests for langextract.visualization."""

import os
import re
import tempfile
from unittest import mock

from absl.testing import absltest

from langextract import visualization
from langextract.core import data

_PALETTE = visualization._PALETTE
_VISUALIZATION_CSS = visualization._VISUALIZATION_CSS


class VisualizationTest(absltest.TestCase):

  def test_assign_colors_basic_assignment(self):

    extractions = [
        data.Extraction(
            extraction_class="CLASS_A",
            extraction_text="text_a",
            char_interval=data.CharInterval(start_pos=0, end_pos=1),
        ),
        data.Extraction(
            extraction_class="CLASS_B",
            extraction_text="text_b",
            char_interval=data.CharInterval(start_pos=1, end_pos=2),
        ),
    ]
    # Classes are sorted alphabetically before color assignment.
    expected_color_map = {
        "CLASS_A": _PALETTE[0],
        "CLASS_B": _PALETTE[1],
    }

    actual_color_map = visualization._assign_colors(extractions)

    self.assertDictEqual(actual_color_map, expected_color_map)

  def test_build_highlighted_text_single_span_correct_html(self):

    text = "Hello world"
    extraction = data.Extraction(
        extraction_class="GREETING",
        extraction_text="Hello",
        char_interval=data.CharInterval(start_pos=0, end_pos=5),
    )
    extractions = [extraction]
    color_map = {"GREETING": "#ff0000"}
    expected_html = (
        '<span class="lx-highlight lx-current-highlight" data-idx="0" '
        'style="background-color:#ff0000;">Hello</span> world'
    )

    actual_html = visualization._build_highlighted_text(
        text, extractions, color_map
    )

    self.assertEqual(actual_html, expected_html)

  def test_build_highlighted_text_escapes_html_in_text_and_tooltip(self):

    text = "Text with <unsafe> content & ampersand."
    extraction = data.Extraction(
        extraction_class="UNSAFE_CLASS",
        extraction_text="<unsafe> content & ampersand.",
        char_interval=data.CharInterval(start_pos=10, end_pos=39),
        attributes={"detail": "Attribute with <tag> & 'quote'"},
    )
    # Highlighting "<unsafe> content & ampersand"
    extractions = [extraction]
    color_map = {"UNSAFE_CLASS": "#00ff00"}
    expected_highlighted_segment = "&lt;unsafe&gt; content &amp; ampersand."
    expected_html = (
        'Text with <span class="lx-highlight lx-current-highlight"'
        ' data-idx="0" '
        f'style="background-color:#00ff00;">{expected_highlighted_segment}</span>'
    )

    actual_html = visualization._build_highlighted_text(
        text, extractions, color_map
    )

    self.assertEqual(actual_html, expected_html)

  @mock.patch.object(
      visualization, "HTML", new=None
  )  # Ensures visualize returns str
  def test_visualize_basic_document_renders_correctly(self):

    doc = data.AnnotatedDocument(
        text="Patient needs Aspirin.",
        extractions=[
            data.Extraction(
                extraction_class="MEDICATION",
                extraction_text="Aspirin",
                char_interval=data.CharInterval(
                    start_pos=14, end_pos=21
                ),  # "Aspirin"
            )
        ],
    )
    # Predictable color based on sorted class name "MEDICATION"
    med_color = _PALETTE[0]
    body_html = (
        'Patient needs <span class="lx-highlight lx-current-highlight"'
        f' data-idx="0" style="background-color:{med_color};">Aspirin</span>.'
    )
    legend_html = (
        '<div class="lx-legend">Highlights Legend: <span class="lx-label" '
        f'style="background-color:{med_color};">MEDICATION</span></div>'
    )
    css_html = _VISUALIZATION_CSS
    expected_components = [
        css_html,
        "lx-animated-wrapper",
        body_html,
        legend_html,
    ]

    actual_html = visualization.visualize(doc)

    # Verify expected components appear in output
    for component in expected_components:
      self.assertIn(component, actual_html)

  @mock.patch.object(
      visualization, "HTML", new=None
  )  # Ensures visualize returns str
  def test_visualize_no_extractions_renders_text_and_empty_legend(self):

    doc = data.AnnotatedDocument(text="No entities here.", extractions=[])
    body_html = (
        '<div class="lx-animated-wrapper"><p>No valid extractions to'
        " animate.</p></div>"
    )
    css_html = _VISUALIZATION_CSS
    expected_html = css_html + body_html

    actual_html = visualization.visualize(doc)

    self.assertEqual(actual_html, expected_html)

  @mock.patch.object(visualization, "HTML", new=None)
  def test_scoped_ids_text_mode(self):
    """Text mode should use instance-scoped element IDs."""
    doc = data.AnnotatedDocument(
        text="Patient needs Aspirin.",
        extractions=[
            data.Extraction(
                extraction_class="MEDICATION",
                extraction_text="Aspirin",
                char_interval=data.CharInterval(start_pos=14, end_pos=21),
            )
        ],
    )

    result = visualization.visualize(doc, _instance_id="test1234")

    self.assertIn('id="test1234_wrapper"', result)
    self.assertIn('id="test1234_attributesContainer"', result)
    self.assertIn('id="test1234_textWindow"', result)
    self.assertIn('id="test1234_progressSlider"', result)
    self.assertIn('id="test1234_entityInfo"', result)
    self.assertIn('id="test1234_posInfo"', result)

  @mock.patch.object(visualization, "HTML", new=None)
  def test_two_visualize_calls_produce_distinct_ids(self):
    """Two visualize() calls should produce different element IDs."""
    doc = data.AnnotatedDocument(
        text="Patient needs Aspirin.",
        extractions=[
            data.Extraction(
                extraction_class="MEDICATION",
                extraction_text="Aspirin",
                char_interval=data.CharInterval(start_pos=14, end_pos=21),
            )
        ],
    )

    result1 = visualization.visualize(doc)
    result2 = visualization.visualize(doc)

    # Extract wrapper IDs.
    ids1 = re.findall(r'id="([a-f0-9]+)_wrapper"', result1)
    ids2 = re.findall(r'id="([a-f0-9]+)_wrapper"', result2)
    self.assertEqual(len(ids1), 1)
    self.assertEqual(len(ids2), 1)
    self.assertNotEqual(ids1[0], ids2[0])

  @mock.patch.object(visualization, "HTML", new=None)
  def test_keyboard_navigation_in_text_mode(self):
    """Text mode JS should include keydown listener."""
    doc = data.AnnotatedDocument(
        text="Patient needs Aspirin.",
        extractions=[
            data.Extraction(
                extraction_class="MEDICATION",
                extraction_text="Aspirin",
                char_interval=data.CharInterval(start_pos=14, end_pos=21),
            )
        ],
    )

    result = visualization.visualize(doc)

    self.assertIn("keydown", result)
    self.assertIn("ArrowRight", result)
    self.assertIn("ArrowLeft", result)

  @mock.patch.object(visualization, "HTML", new=None)
  def test_no_global_function_assignments(self):
    """JS should not assign global window.* functions."""
    doc = data.AnnotatedDocument(
        text="Patient needs Aspirin.",
        extractions=[
            data.Extraction(
                extraction_class="MEDICATION",
                extraction_text="Aspirin",
                char_interval=data.CharInterval(start_pos=14, end_pos=21),
            )
        ],
    )

    result = visualization.visualize(doc)

    self.assertNotIn("window.playPause", result)
    self.assertNotIn("window.nextExtraction", result)
    self.assertNotIn("window.prevExtraction", result)
    self.assertNotIn("window.jumpToExtraction", result)


def _create_test_pdf(text="Hello world. This is a test document."):
  """Create a simple test PDF using pymupdf and return the path."""
  from langextract import pdf as pdf_module

  fitz = pdf_module._import_pymupdf()
  tmp = tempfile.NamedTemporaryFile(suffix=".pdf", delete=False)
  tmp.close()
  doc = fitz.open()
  page = doc.new_page()
  page.insert_text((72, 72), text, fontsize=12)
  doc.save(tmp.name)
  doc.close()
  return tmp.name


class PdfVisualizationTest(absltest.TestCase):

  @mock.patch.object(visualization, "HTML", new=None)
  def test_visualize_with_explicit_pdf_path(self):
    pdf_text = "Patient needs Aspirin daily."
    pdf_path = _create_test_pdf(pdf_text)
    try:
      # Load PDF to get the actual extracted text for the document.
      from langextract import pdf as pdf_module

      ctx = pdf_module.load_pdf(pdf_path)
      # Find where "Aspirin" appears in the extracted text.
      start = ctx.text.find("Aspirin")
      self.assertNotEqual(start, -1, "Aspirin not found in PDF text")
      end = start + len("Aspirin")

      doc = data.AnnotatedDocument(
          text=ctx.text,
          extractions=[
              data.Extraction(
                  extraction_class="MEDICATION",
                  extraction_text="Aspirin",
                  char_interval=data.CharInterval(
                      start_pos=start, end_pos=end
                  ),
              )
          ],
      )

      result = visualization.visualize(doc, pdf_path=pdf_path)

      self.assertIn("lx-pdf-page", result)
      self.assertIn("lx-pdf-highlight-rect", result)
      self.assertIn("lx-pdf-pages-container", result)
      # Accept either JPEG or PNG data URIs.
      self.assertRegex(result, r'data:image/(jpeg|png);base64,')
    finally:
      os.unlink(pdf_path)

  @mock.patch.object(visualization, "HTML", new=None)
  def test_visualize_auto_detects_pdf_from_source_metadata(self):
    pdf_text = "Patient needs Aspirin daily."
    pdf_path = _create_test_pdf(pdf_text)
    try:
      from langextract import pdf as pdf_module

      ctx = pdf_module.load_pdf(pdf_path)
      start = ctx.text.find("Aspirin")
      end = start + len("Aspirin")

      doc = data.AnnotatedDocument(
          text=ctx.text,
          extractions=[
              data.Extraction(
                  extraction_class="MEDICATION",
                  extraction_text="Aspirin",
                  char_interval=data.CharInterval(
                      start_pos=start, end_pos=end
                  ),
              )
          ],
          source_metadata={
              "source_type": "pdf",
              "pdf_path": os.path.abspath(pdf_path),
          },
      )

      result = visualization.visualize(doc)

      self.assertIn("lx-pdf-page", result)
      self.assertIn("lx-pdf-highlight-rect", result)
    finally:
      os.unlink(pdf_path)

  @mock.patch.object(visualization, "HTML", new=None)
  def test_visualize_falls_back_to_text_when_no_pdf(self):
    doc = data.AnnotatedDocument(
        text="Patient needs Aspirin.",
        extractions=[
            data.Extraction(
                extraction_class="MEDICATION",
                extraction_text="Aspirin",
                char_interval=data.CharInterval(
                    start_pos=14, end_pos=21
                ),
            )
        ],
    )

    result = visualization.visualize(doc)

    # Should use text mode, not PDF mode.
    self.assertNotIn("lx-pdf-page", result)
    self.assertIn("lx-text-window", result)
    self.assertIn("lx-highlight", result)

  @mock.patch.object(visualization, "HTML", new=None)
  def test_visualize_falls_back_when_pdf_missing(self):
    doc = data.AnnotatedDocument(
        text="Patient needs Aspirin.",
        extractions=[
            data.Extraction(
                extraction_class="MEDICATION",
                extraction_text="Aspirin",
                char_interval=data.CharInterval(
                    start_pos=14, end_pos=21
                ),
            )
        ],
        source_metadata={
            "source_type": "pdf",
            "pdf_path": "/tmp/nonexistent_file_for_test.pdf",
        },
    )

    with self.assertWarns(UserWarning):
      result = visualization.visualize(doc)

    # Should fall back to text mode.
    self.assertNotIn("lx-pdf-page", result)
    self.assertIn("lx-text-window", result)

  @mock.patch.object(visualization, "HTML", new=None)
  def test_pdf_mode_scoped_ids(self):
    """PDF mode should use instance-scoped element IDs."""
    pdf_path = _create_test_pdf("Patient needs Aspirin daily.")
    try:
      from langextract import pdf as pdf_module

      ctx = pdf_module.load_pdf(pdf_path)
      start = ctx.text.find("Aspirin")
      end = start + len("Aspirin")

      doc = data.AnnotatedDocument(
          text=ctx.text,
          extractions=[
              data.Extraction(
                  extraction_class="MEDICATION",
                  extraction_text="Aspirin",
                  char_interval=data.CharInterval(
                      start_pos=start, end_pos=end
                  ),
              )
          ],
      )

      result = visualization.visualize(
          doc, pdf_path=pdf_path, _instance_id="pdftest1"
      )

      self.assertIn('id="pdftest1_wrapper"', result)
      self.assertIn('id="pdftest1_attributesContainer"', result)
      self.assertIn('id="pdftest1_pdfPagesContainer"', result)
    finally:
      os.unlink(pdf_path)

  @mock.patch.object(visualization, "HTML", new=None)
  def test_pdf_mode_has_tooltips(self):
    """PDF highlight rects should contain tooltip spans."""
    pdf_path = _create_test_pdf("Patient needs Aspirin daily.")
    try:
      from langextract import pdf as pdf_module

      ctx = pdf_module.load_pdf(pdf_path)
      start = ctx.text.find("Aspirin")
      end = start + len("Aspirin")

      doc = data.AnnotatedDocument(
          text=ctx.text,
          extractions=[
              data.Extraction(
                  extraction_class="MEDICATION",
                  extraction_text="Aspirin",
                  char_interval=data.CharInterval(
                      start_pos=start, end_pos=end
                  ),
              )
          ],
      )

      result = visualization.visualize(doc, pdf_path=pdf_path)

      self.assertIn("lx-pdf-tooltip", result)
      self.assertIn("MEDICATION", result)
    finally:
      os.unlink(pdf_path)

  @mock.patch.object(visualization, "HTML", new=None)
  def test_pdf_mode_no_global_functions(self):
    """PDF mode JS should not assign global window.* functions."""
    pdf_path = _create_test_pdf("Patient needs Aspirin daily.")
    try:
      from langextract import pdf as pdf_module

      ctx = pdf_module.load_pdf(pdf_path)
      start = ctx.text.find("Aspirin")
      end = start + len("Aspirin")

      doc = data.AnnotatedDocument(
          text=ctx.text,
          extractions=[
              data.Extraction(
                  extraction_class="MEDICATION",
                  extraction_text="Aspirin",
                  char_interval=data.CharInterval(
                      start_pos=start, end_pos=end
                  ),
              )
          ],
      )

      result = visualization.visualize(doc, pdf_path=pdf_path)

      self.assertNotIn("window.playPause", result)
      self.assertNotIn("window.nextExtraction", result)
    finally:
      os.unlink(pdf_path)


class HasHierarchyDataTest(absltest.TestCase):

  def test_true_when_section_present(self):
    extractions = [
        data.Extraction(
            extraction_class="A",
            extraction_text="text",
            char_interval=data.CharInterval(start_pos=0, end_pos=4),
            attributes={"section": "Intro"},
        ),
    ]
    self.assertTrue(visualization._has_hierarchy_data(extractions))

  def test_false_when_no_section(self):
    extractions = [
        data.Extraction(
            extraction_class="A",
            extraction_text="text",
            char_interval=data.CharInterval(start_pos=0, end_pos=4),
            attributes={"other": "value"},
        ),
    ]
    self.assertFalse(visualization._has_hierarchy_data(extractions))

  def test_false_when_no_attributes(self):
    extractions = [
        data.Extraction(
            extraction_class="A",
            extraction_text="text",
            char_interval=data.CharInterval(start_pos=0, end_pos=4),
        ),
    ]
    self.assertFalse(visualization._has_hierarchy_data(extractions))

  def test_false_for_empty_list(self):
    self.assertFalse(visualization._has_hierarchy_data([]))


class BuildTreeDataTest(absltest.TestCase):

  def test_parent_child_nesting(self):
    extractions = [
        data.Extraction(
            extraction_class="A",
            extraction_text="parent",
            char_interval=data.CharInterval(start_pos=0, end_pos=6),
            attributes={"section": "Chapter 1"},
        ),
        data.Extraction(
            extraction_class="A",
            extraction_text="child",
            char_interval=data.CharInterval(start_pos=7, end_pos=12),
            attributes={
                "section": "Section 1.1",
                "parent_section": "Chapter 1",
            },
        ),
    ]
    color_map = {"A": "#aaa"}
    tree = visualization._build_tree_data(extractions, color_map)

    self.assertLen(tree, 1)
    self.assertEqual(tree[0]["section"], "Chapter 1")
    self.assertLen(tree[0]["children"], 1)
    self.assertEqual(tree[0]["children"][0]["section"], "Section 1.1")

  def test_orphan_goes_to_root(self):
    extractions = [
        data.Extraction(
            extraction_class="A",
            extraction_text="orphan",
            char_interval=data.CharInterval(start_pos=0, end_pos=6),
            attributes={
                "section": "Section 2.1",
                "parent_section": "Missing Chapter",
            },
        ),
    ]
    color_map = {"A": "#aaa"}
    tree = visualization._build_tree_data(extractions, color_map)

    self.assertLen(tree, 1)
    self.assertEqual(tree[0]["section"], "Section 2.1")

  def test_empty_when_no_sections(self):
    extractions = [
        data.Extraction(
            extraction_class="A",
            extraction_text="text",
            char_interval=data.CharInterval(start_pos=0, end_pos=4),
        ),
    ]
    color_map = {"A": "#aaa"}
    tree = visualization._build_tree_data(extractions, color_map)

    self.assertEmpty(tree)

  def test_extraction_index_preserved(self):
    extractions = [
        data.Extraction(
            extraction_class="A",
            extraction_text="no section",
            char_interval=data.CharInterval(start_pos=0, end_pos=5),
        ),
        data.Extraction(
            extraction_class="B",
            extraction_text="has section",
            char_interval=data.CharInterval(start_pos=6, end_pos=11),
            attributes={"section": "S1"},
        ),
    ]
    color_map = {"A": "#aaa", "B": "#bbb"}
    tree = visualization._build_tree_data(extractions, color_map)

    self.assertLen(tree, 1)
    self.assertEqual(tree[0]["extractionIndex"], 1)
    self.assertEqual(tree[0]["color"], "#bbb")


class BuildTreeHtmlTest(absltest.TestCase):

  def test_empty_for_empty_input(self):
    self.assertEqual(visualization._build_tree_html([], "t1"), "")

  def test_contains_expected_classes_and_data_attrs(self):
    tree_data = [{
        "section": "Ch1",
        "label": "Ch1",
        "extractionIndex": 0,
        "color": "#aaa",
        "children": [{
            "section": "S1.1",
            "label": "S1.1",
            "extractionIndex": 1,
            "color": "#bbb",
            "children": [],
        }],
    }]

    result = visualization._build_tree_html(tree_data, "test42")

    self.assertIn('class="lx-tree-panel"', result)
    self.assertIn('id="test42_treePanel"', result)
    self.assertIn('data-tree-idx="0"', result)
    self.assertIn('data-tree-idx="1"', result)
    self.assertIn('data-tree-section="Ch1"', result)
    self.assertIn('data-tree-section="S1.1"', result)
    self.assertIn("lx-tree-toggle", result)
    self.assertIn("lx-tree-arrow", result)
    self.assertIn("lx-tree-label", result)
    self.assertIn("lx-tree-children", result)

  def test_leaf_node_has_leaf_class(self):
    tree_data = [{
        "section": "Leaf",
        "label": "Leaf",
        "extractionIndex": 0,
        "color": "#ccc",
        "children": [],
    }]

    result = visualization._build_tree_html(tree_data, "t2")

    self.assertIn("lx-tree-leaf", result)

  def test_uses_iid_in_panel_id(self):
    tree_data = [{
        "section": "A",
        "label": "A",
        "extractionIndex": 0,
        "color": "#ddd",
        "children": [],
    }]

    result = visualization._build_tree_html(tree_data, "myid")

    self.assertIn('id="myid_treePanel"', result)


class PdfHierarchyTreeIntegrationTest(absltest.TestCase):

  @mock.patch.object(visualization, "HTML", new=None)
  def test_pdf_with_hierarchy_shows_tree(self):
    pdf_text = "Chapter 1 intro. Section 1.1 details."
    pdf_path = _create_test_pdf(pdf_text)
    try:
      from langextract import pdf as pdf_module

      ctx = pdf_module.load_pdf(pdf_path)

      start_ch = ctx.text.find("Chapter")
      start_sec = ctx.text.find("Section")
      if start_ch == -1 or start_sec == -1:
        self.skipTest("PDF text extraction did not find expected strings")

      doc = data.AnnotatedDocument(
          text=ctx.text,
          extractions=[
              data.Extraction(
                  extraction_class="HEADING",
                  extraction_text="Chapter 1 intro",
                  char_interval=data.CharInterval(
                      start_pos=start_ch, end_pos=start_ch + 15
                  ),
                  attributes={"section": "Chapter 1"},
              ),
              data.Extraction(
                  extraction_class="HEADING",
                  extraction_text="Section 1.1 details",
                  char_interval=data.CharInterval(
                      start_pos=start_sec, end_pos=start_sec + 19
                  ),
                  attributes={
                      "section": "Section 1.1",
                      "parent_section": "Chapter 1",
                  },
              ),
          ],
      )

      result = visualization.visualize(
          doc, pdf_path=pdf_path, _instance_id="hier1"
      )

      # Tree panel should be present.
      self.assertIn("lx-tree-panel", result)
      self.assertIn("lx-pdf-layout", result)
      self.assertIn("lx-pdf-content-area", result)
      self.assertIn('id="hier1_treePanel"', result)
      self.assertIn('data-tree-section="Chapter 1"', result)
      self.assertIn('data-tree-section="Section 1.1"', result)
      # Tree CSS should be present.
      self.assertIn(".lx-tree-panel", result)
      # Tree JS should be present.
      self.assertIn("updateTreeHighlight", result)
      self.assertIn("collapseAll", result)
    finally:
      os.unlink(pdf_path)

  @mock.patch.object(visualization, "HTML", new=None)
  def test_pdf_without_hierarchy_no_tree(self):
    pdf_text = "Patient needs Aspirin daily."
    pdf_path = _create_test_pdf(pdf_text)
    try:
      from langextract import pdf as pdf_module

      ctx = pdf_module.load_pdf(pdf_path)
      start = ctx.text.find("Aspirin")
      self.assertNotEqual(start, -1)
      end = start + len("Aspirin")

      doc = data.AnnotatedDocument(
          text=ctx.text,
          extractions=[
              data.Extraction(
                  extraction_class="MEDICATION",
                  extraction_text="Aspirin",
                  char_interval=data.CharInterval(
                      start_pos=start, end_pos=end
                  ),
              )
          ],
      )

      result = visualization.visualize(doc, pdf_path=pdf_path)

      # Tree panel should NOT be present.
      self.assertNotIn("lx-tree-panel", result)
      self.assertNotIn("lx-pdf-layout", result)
      self.assertNotIn("updateTreeHighlight", result)
      # PDF content should still be present.
      self.assertIn("lx-pdf-pages-container", result)
      self.assertIn("lx-pdf-highlight-rect", result)
    finally:
      os.unlink(pdf_path)

  @mock.patch.object(visualization, "HTML", new=None)
  def test_tree_css_only_when_hierarchy_present(self):
    """_TREE_CSS should only appear when extractions have section attrs."""
    pdf_text = "Some text content here."
    pdf_path = _create_test_pdf(pdf_text)
    try:
      from langextract import pdf as pdf_module

      ctx = pdf_module.load_pdf(pdf_path)
      start = ctx.text.find("Some")
      if start == -1:
        self.skipTest("PDF text extraction did not find expected strings")
      end = start + len("Some")

      # Without hierarchy.
      doc_no_hier = data.AnnotatedDocument(
          text=ctx.text,
          extractions=[
              data.Extraction(
                  extraction_class="TEXT",
                  extraction_text="Some",
                  char_interval=data.CharInterval(
                      start_pos=start, end_pos=end
                  ),
              )
          ],
      )
      result_no_hier = visualization.visualize(
          doc_no_hier, pdf_path=pdf_path
      )
      self.assertNotIn(".lx-tree-panel", result_no_hier)

      # With hierarchy.
      doc_hier = data.AnnotatedDocument(
          text=ctx.text,
          extractions=[
              data.Extraction(
                  extraction_class="TEXT",
                  extraction_text="Some",
                  char_interval=data.CharInterval(
                      start_pos=start, end_pos=end
                  ),
                  attributes={"section": "Intro"},
              )
          ],
      )
      result_hier = visualization.visualize(doc_hier, pdf_path=pdf_path)
      self.assertIn(".lx-tree-panel", result_hier)
    finally:
      os.unlink(pdf_path)


if __name__ == "__main__":
  absltest.main()
