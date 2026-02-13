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

"""Tests for langextract.postprocess."""

import re

from absl.testing import absltest

from langextract import postprocess
from langextract.core import data


# Sample CSI-format text for testing.
_CSI_TEXT = """\
PART 1 GENERAL
1.01 SUMMARY
A.
Section includes: HVAC equipment.
B.
Related sections: Electrical, Plumbing.
1.02 SUBMITTALS
A.
Submit product data for all equipment.
B.
Submit shop drawings showing layout.
PART 2 PRODUCTS
2.01 MANUFACTURERS
A.
Basis of design: Carrier.
B.
Acceptable manufacturers: Trane, Lennox.
2.02 EQUIPMENT
A.
Provide fan coil units with enclosure.
1.
Motor shall be 1/4 HP.
a.
Motor speed: 1075 RPM.
PART 3 EXECUTION
3.01 INSTALLATION
A.
Install equipment per manufacturer instructions.
B.
Mount units on vibration isolators.
3.02 TESTING
A.
Perform operational test of all equipment.
B.
Clean all equipment after installation.
"""

# Text with numparen markers (level 5).
_NUMPAREN_TEXT = """\
PART 1 GENERAL
1.01 SUMMARY
A.
Section includes:
1)
HVAC equipment.
2)
Plumbing fixtures.
"""

# Text with page headers interspersed.
_HEADER_PATTERN = r"^--- Page \d+ ---$"
_TEXT_WITH_HEADERS = """\
PART 1 GENERAL
1.01 SUMMARY
A.
Section includes: HVAC equipment.
--- Page 2 ---
B.
Related sections: Electrical.
"""

# Text where a structural marker pattern appears inside a page header.
_HEADER_WITH_MARKER_PATTERN = r"^---.*---$"
_TEXT_HEADER_CONTAINS_MARKER = """\
PART 1 GENERAL
1.01 SUMMARY
A.
Content before header.
--- A. fake marker ---
B.
Content after header.
"""


class ParseStructureTest(absltest.TestCase):

  def test_parses_part_markers(self):
    markers = postprocess.parse_structure(_CSI_TEXT)
    parts = [m for m in markers if m.marker_type == "part"]
    self.assertLen(parts, 3)
    self.assertEqual(parts[0].label, "PART 1")
    self.assertEqual(parts[1].label, "PART 2")
    self.assertEqual(parts[2].label, "PART 3")
    self.assertEqual(parts[0].level, 0)

  def test_parses_section_markers(self):
    markers = postprocess.parse_structure(_CSI_TEXT)
    sections = [m for m in markers if m.marker_type == "section"]
    labels = [m.label for m in sections]
    self.assertIn("1.01", labels)
    self.assertIn("1.02", labels)
    self.assertIn("2.01", labels)
    self.assertIn("2.02", labels)
    self.assertIn("3.01", labels)
    self.assertIn("3.02", labels)
    self.assertEqual(sections[0].level, 1)

  def test_parses_letter_markers(self):
    markers = postprocess.parse_structure(_CSI_TEXT)
    letters = [m for m in markers if m.marker_type == "letter"]
    self.assertGreater(len(letters), 0)
    self.assertTrue(all(m.label.isupper() for m in letters))
    self.assertEqual(letters[0].level, 2)

  def test_parses_number_markers(self):
    markers = postprocess.parse_structure(_CSI_TEXT)
    numbers = [m for m in markers if m.marker_type == "number"]
    self.assertGreater(len(numbers), 0)
    self.assertEqual(numbers[0].level, 3)

  def test_parses_subletter_markers(self):
    markers = postprocess.parse_structure(_CSI_TEXT)
    subletters = [m for m in markers if m.marker_type == "subletter"]
    self.assertGreater(len(subletters), 0)
    self.assertTrue(all(m.label.islower() for m in subletters))
    self.assertEqual(subletters[0].level, 4)

  def test_assigns_section_context(self):
    markers = postprocess.parse_structure(_CSI_TEXT)
    # Find a letter marker under 1.02 SUBMITTALS.
    submittals_letters = [
        m
        for m in markers
        if m.marker_type == "letter" and "1.02" in m.section
    ]
    self.assertGreater(len(submittals_letters), 0)
    self.assertIn("SUBMITTALS", submittals_letters[0].section)

  def test_assigns_parent_section_context(self):
    markers = postprocess.parse_structure(_CSI_TEXT)
    # Letter markers under PART 2 should have parent_section set.
    part2_letters = [
        m
        for m in markers
        if m.marker_type == "letter" and "PART 2" in m.parent_section
    ]
    self.assertGreater(len(part2_letters), 0)

  def test_skips_markers_inside_page_headers(self):
    # The header line contains no structural markers, but let's ensure
    # markers aren't incorrectly detected in header regions.
    markers_no_header = postprocess.parse_structure(_TEXT_WITH_HEADERS)
    markers_with_header = postprocess.parse_structure(
        _TEXT_WITH_HEADERS, page_header_pattern=_HEADER_PATTERN
    )
    # Both should find markers, but any marker inside header is skipped.
    # In this test, no actual structural marker falls in the header line,
    # so counts should be equal.
    self.assertEqual(len(markers_no_header), len(markers_with_header))

  def test_parses_numparen_markers(self):
    markers = postprocess.parse_structure(_NUMPAREN_TEXT)
    numparens = [m for m in markers if m.marker_type == "numparen"]
    self.assertLen(numparens, 2)
    self.assertEqual(numparens[0].label, "1")
    self.assertEqual(numparens[1].label, "2")
    self.assertEqual(numparens[0].level, 5)

  def test_skips_marker_inside_header_region(self):
    # The header "--- A. fake marker ---" contains "A." which could match
    # a letter marker. It should be skipped.
    markers = postprocess.parse_structure(
        _TEXT_HEADER_CONTAINS_MARKER,
        page_header_pattern=_HEADER_WITH_MARKER_PATTERN,
    )
    letters = [m for m in markers if m.marker_type == "letter"]
    labels = [m.label for m in letters]
    # "A" from line 3 and "B" from line 6 should be present.
    # The "A" inside the header line should NOT be present.
    self.assertLen(letters, 2)
    self.assertEqual(labels, ["A", "B"])

  def test_returns_empty_for_non_structured_text(self):
    markers = postprocess.parse_structure("Just some plain text here.")
    self.assertEmpty(markers)

  def test_markers_sorted_by_position(self):
    markers = postprocess.parse_structure(_CSI_TEXT)
    positions = [m.pos for m in markers]
    self.assertEqual(positions, sorted(positions))

  def test_content_end_covers_to_next_marker(self):
    markers = postprocess.parse_structure(_CSI_TEXT)
    for i in range(len(markers) - 1):
      self.assertEqual(markers[i].content_end, markers[i + 1].pos)


  def test_parses_multi_letter_markers(self):
    text = """\
PART 1 GENERAL
1.01 SUMMARY
A.
First item.
B.
Second item.
AA.
Twenty-seventh item.
"""
    markers = postprocess.parse_structure(text)
    letters = [m for m in markers if m.marker_type == "letter"]
    labels = [m.label for m in letters]
    self.assertIn("A", labels)
    self.assertIn("B", labels)
    self.assertIn("AA", labels)

  def test_filters_out_of_sequence_letter(self):
    text = """\
PART 1 GENERAL
1.01 SUMMARY
A.
First item.
Z.
This Z is out of sequence — likely a false positive.
B.
Second item.
"""
    markers = postprocess.parse_structure(text)
    letters = [m for m in markers if m.marker_type == "letter"]
    labels = [m.label for m in letters]
    # Z should be removed as out-of-sequence (A->Z skips B-Y, but the
    # validator checks strict ordering: Z > A is true, so Z is kept.
    # But B < Z is out of sequence, so B should be removed.
    # Actually: A=1, Z=26, B=2. Z>A passes. B<Z fails, so B is removed.
    self.assertIn("A", labels)
    self.assertIn("Z", labels)
    self.assertNotIn("B", labels)

  def test_sequence_validation_compares_against_last_surviving(self):
    """After removing C from [A,F,C,D], D should also be removed since D<F."""
    text = """\
PART 1 GENERAL
1.01 SUMMARY
A.
First.
F.
Jumped ahead.
C.
Out of order.
D.
Also out of order relative to F.
"""
    markers = postprocess.parse_structure(text)
    letters = [m for m in markers if m.marker_type == "letter"]
    labels = [m.label for m in letters]
    # A(1) and F(6) survive. C(3)<F(6) removed, D(4)<F(6) also removed
    # because the algorithm compares against last surviving (F), not
    # against the removed C.
    self.assertEqual(labels, ["A", "F"])

  def test_number_markers_not_sequence_validated(self):
    """Number markers are NOT sequence-validated because they reset under
    each parent letter marker (e.g., A.1, A.2, B.1 is valid)."""
    text = """\
PART 1 GENERAL
1.01 SUMMARY
A.
Content.
1.
First.
5.
Fifth.
2.
This is kept — numbers are not sequence-validated.
"""
    markers = postprocess.parse_structure(text)
    numbers = [m for m in markers if m.marker_type == "number"]
    labels = [m.label for m in numbers]
    # All numbers are kept since only letters are sequence-validated.
    self.assertLen(numbers, 3)
    self.assertIn("1", labels)
    self.assertIn("5", labels)
    self.assertIn("2", labels)


class ClipSpanTest(absltest.TestCase):

  def test_no_headers(self):
    result = postprocess._clip_span(0, 100, [])
    self.assertEqual(result, [(0, 100)])

  def test_header_in_middle(self):
    result = postprocess._clip_span(0, 100, [(40, 60)])
    self.assertEqual(result, [(0, 40), (60, 100)])

  def test_header_at_start(self):
    result = postprocess._clip_span(0, 100, [(0, 20)])
    self.assertEqual(result, [(20, 100)])

  def test_header_at_end(self):
    result = postprocess._clip_span(0, 100, [(80, 100)])
    self.assertEqual(result, [(0, 80)])

  def test_header_covers_entire_span(self):
    result = postprocess._clip_span(10, 50, [(0, 60)])
    self.assertEqual(result, [])

  def test_multiple_headers(self):
    result = postprocess._clip_span(0, 100, [(20, 30), (60, 70)])
    self.assertEqual(result, [(0, 20), (30, 60), (70, 100)])


class ClassifyCsiItemTest(absltest.TestCase):

  def test_submittal_classification(self):
    marker = postprocess.StructuralMarker(
        pos=0,
        end=3,
        content_end=50,
        level=2,
        marker_type="letter",
        label="A",
        content="Submit product data for all equipment.",
        section="1.02 SUBMITTALS",
        parent_section="PART 1 GENERAL",
    )
    self.assertEqual(postprocess.classify_csi_item(marker), "submittal")

  def test_standard_classification(self):
    marker = postprocess.StructuralMarker(
        pos=0,
        end=3,
        content_end=50,
        level=2,
        marker_type="letter",
        label="A",
        content="ASTM C150 - Portland Cement.",
        section="1.03 REFERENCES",
        parent_section="PART 1 GENERAL",
    )
    self.assertEqual(postprocess.classify_csi_item(marker), "standard")

  def test_manufacturer_classification(self):
    marker = postprocess.StructuralMarker(
        pos=0,
        end=3,
        content_end=50,
        level=2,
        marker_type="letter",
        label="A",
        content="Basis of design: Carrier.",
        section="2.01 MANUFACTURERS",
        parent_section="PART 2 PRODUCTS",
    )
    self.assertEqual(postprocess.classify_csi_item(marker), "manufacturer")

  def test_fan_spec_classification(self):
    marker = postprocess.StructuralMarker(
        pos=0,
        end=3,
        content_end=50,
        level=2,
        marker_type="letter",
        label="A",
        content="Fan shall be direct drive centrifugal.",
        section="2.02 FAN COIL UNITS",
        parent_section="PART 2 PRODUCTS",
    )
    self.assertEqual(postprocess.classify_csi_item(marker), "fan_spec")

  def test_enclosure_spec_classification(self):
    marker = postprocess.StructuralMarker(
        pos=0,
        end=3,
        content_end=50,
        level=2,
        marker_type="letter",
        label="A",
        content="Provide insulated enclosure with access panels.",
        section="2.02 EQUIPMENT",
        parent_section="PART 2 PRODUCTS",
    )
    self.assertEqual(
        postprocess.classify_csi_item(marker), "enclosure_spec"
    )

  def test_installation_req_classification(self):
    marker = postprocess.StructuralMarker(
        pos=0,
        end=3,
        content_end=50,
        level=2,
        marker_type="letter",
        label="A",
        content="Install equipment per manufacturer instructions.",
        section="3.01 INSTALLATION",
        parent_section="PART 3 EXECUTION",
    )
    self.assertEqual(
        postprocess.classify_csi_item(marker), "installation_req"
    )

  def test_test_operational_classification(self):
    marker = postprocess.StructuralMarker(
        pos=0,
        end=3,
        content_end=50,
        level=2,
        marker_type="letter",
        label="A",
        content="Perform operational test of all equipment.",
        section="3.02 TESTING",
        parent_section="PART 3 EXECUTION",
    )
    self.assertEqual(
        postprocess.classify_csi_item(marker), "test_operational"
    )

  def test_cleaning_req_classification(self):
    marker = postprocess.StructuralMarker(
        pos=0,
        end=3,
        content_end=50,
        level=2,
        marker_type="letter",
        label="A",
        content="Clean all equipment and remove debris.",
        section="3.03 CLEANING",
        parent_section="PART 3 EXECUTION",
    )
    self.assertEqual(
        postprocess.classify_csi_item(marker), "cleaning_req"
    )

  def test_fallback_classification(self):
    marker = postprocess.StructuralMarker(
        pos=0,
        end=3,
        content_end=50,
        level=2,
        marker_type="letter",
        label="A",
        content="Miscellaneous item with no keywords.",
        section="1.05 MISCELLANEOUS",
        parent_section="PART 1 GENERAL",
    )
    self.assertEqual(postprocess.classify_csi_item(marker), "general_item")

  def test_unclassified_no_context(self):
    marker = postprocess.StructuralMarker(
        pos=0,
        end=3,
        content_end=50,
        level=2,
        marker_type="letter",
        label="A",
        content="Some content.",
        section="",
        parent_section="",
    )
    self.assertEqual(postprocess.classify_csi_item(marker), "unclassified")

  def test_word_boundary_prevents_pan_matching_panel(self):
    """'pan' should NOT match 'panel' — word boundary prevents it."""
    marker = postprocess.StructuralMarker(
        pos=0,
        end=3,
        content_end=50,
        level=2,
        marker_type="letter",
        label="A",
        content="Provide access panel for equipment.",
        section="2.02 EQUIPMENT",
        parent_section="PART 2 PRODUCTS",
    )
    result = postprocess.classify_csi_item(marker)
    self.assertNotEqual(result, "drain_spec")

  def test_word_boundary_prevents_set_matching_offset(self):
    """'set' should NOT match 'offset' — word boundary prevents it."""
    marker = postprocess.StructuralMarker(
        pos=0,
        end=3,
        content_end=50,
        level=2,
        marker_type="letter",
        label="A",
        content="Offset duct connections as required.",
        section="3.01 INSTALLATION",
        parent_section="PART 3 EXECUTION",
    )
    result = postprocess.classify_csi_item(marker)
    # Should match "duct" not "set" (from "offset").
    self.assertNotEqual(result, "installation_req")

  def test_word_boundary_pan_matches_standalone(self):
    """'pan' should match when it appears as a standalone word."""
    marker = postprocess.StructuralMarker(
        pos=0,
        end=3,
        content_end=50,
        level=2,
        marker_type="letter",
        label="A",
        content="Provide condensate drain pan.",
        section="2.02 EQUIPMENT",
        parent_section="PART 2 PRODUCTS",
    )
    self.assertEqual(postprocess.classify_csi_item(marker), "drain_spec")

  def test_section_10_dispatches_to_general(self):
    """Section 10.01 should NOT be dispatched to section 1 keywords."""
    marker = postprocess.StructuralMarker(
        pos=0,
        end=3,
        content_end=50,
        level=2,
        marker_type="letter",
        label="A",
        content="Some general content.",
        section="10.01 SPECIALTIES",
        parent_section="PART 10 SPECIALTIES",
    )
    # Section 10 doesn't map to PART 1/2/3, so should fall through
    # to parent_section lookup. "PART 10" doesn't match any known part.
    result = postprocess.classify_csi_item(marker)
    self.assertEqual(result, "unclassified")


class SnapToStructureTest(absltest.TestCase):

  def _make_doc(self, text, extractions):
    return data.AnnotatedDocument(
        document_id="test_doc",
        text=text,
        extractions=extractions,
    )

  def test_extends_spans_to_structural_boundaries(self):
    # Create a doc where an extraction covers part of a letter item.
    text = _CSI_TEXT
    markers = postprocess.parse_structure(text)

    # Find the first letter marker.
    letter = next(m for m in markers if m.marker_type == "letter")
    # Create an extraction that covers only part of this letter item.
    mid = (letter.pos + letter.content_end) // 2
    ext = data.Extraction(
        extraction_class="test_class",
        extraction_text=text[mid : mid + 10],
        char_interval=data.CharInterval(start_pos=mid, end_pos=mid + 10),
    )
    doc = self._make_doc(text, [ext])
    result = postprocess.snap_to_structure(doc, gap_fill=False)

    # The extended extraction should cover the full letter item.
    self.assertLen(result.extractions, 1)
    result_ext = result.extractions[0]
    self.assertEqual(result_ext.char_interval.start_pos, letter.pos)
    self.assertEqual(result_ext.char_interval.end_pos, letter.content_end)

  def test_gap_fills_uncovered_items(self):
    # Create a doc with text but no extractions.
    doc = self._make_doc(_CSI_TEXT, [])
    result = postprocess.snap_to_structure(doc, extend_spans=False)

    # Gap fill should create extractions for each leaf-level marker.
    markers = postprocess.parse_structure(_CSI_TEXT)
    leaf_markers = [
        m for m in markers if m.marker_type not in ("part", "section")
    ]
    self.assertGreater(len(result.extractions), 0)
    self.assertLen(result.extractions, len(leaf_markers))

  def test_gap_fill_uses_classifier(self):
    doc = self._make_doc(_CSI_TEXT, [])
    result = postprocess.snap_to_structure(doc, extend_spans=False)

    classes = {e.extraction_class for e in result.extractions}
    # Should have various CSI classes, not just one.
    self.assertGreater(len(classes), 1)

  def test_gap_fill_sets_section_attributes(self):
    doc = self._make_doc(_CSI_TEXT, [])
    result = postprocess.snap_to_structure(doc, extend_spans=False)

    for ext in result.extractions:
      self.assertIn("section", ext.attributes)
      self.assertIn("parent_section", ext.attributes)
      # New structural keys should also be present.
      self.assertIn("marker_label", ext.attributes)

  def test_handles_page_headers(self):
    doc = self._make_doc(_TEXT_WITH_HEADERS, [])
    result = postprocess.snap_to_structure(
        doc,
        extend_spans=False,
        page_header_pattern=_HEADER_PATTERN,
    )
    # No extraction should include the header text.
    for ext in result.extractions:
      self.assertNotIn("--- Page", ext.extraction_text)

  def test_preserves_original_extraction_attributes(self):
    text = _CSI_TEXT
    markers = postprocess.parse_structure(text)
    letter = next(m for m in markers if m.marker_type == "letter")
    mid = (letter.pos + letter.content_end) // 2

    ext = data.Extraction(
        extraction_class="my_class",
        extraction_text=text[mid : mid + 10],
        char_interval=data.CharInterval(start_pos=mid, end_pos=mid + 10),
        description="test description",
        attributes={"key": "value"},
        extraction_index=42,
        group_index=7,
    )
    doc = self._make_doc(text, [ext])
    result = postprocess.snap_to_structure(doc, gap_fill=False)

    result_ext = result.extractions[0]
    self.assertEqual(result_ext.extraction_class, "my_class")
    self.assertEqual(result_ext.description, "test description")
    # Original keys are preserved; structural keys are added.
    self.assertEqual(result_ext.attributes["key"], "value")
    self.assertIn("section", result_ext.attributes)
    self.assertIn("parent_section", result_ext.attributes)
    self.assertEqual(result_ext.extraction_index, 42)
    self.assertEqual(result_ext.group_index, 7)

  def test_noop_when_both_disabled(self):
    text = _CSI_TEXT
    ext = data.Extraction(
        extraction_class="test",
        extraction_text="hello",
        char_interval=data.CharInterval(start_pos=0, end_pos=5),
    )
    doc = self._make_doc(text, [ext])
    result = postprocess.snap_to_structure(
        doc, extend_spans=False, gap_fill=False
    )
    self.assertLen(result.extractions, 1)
    self.assertEqual(
        result.extractions[0].char_interval.start_pos, 0
    )
    self.assertEqual(
        result.extractions[0].char_interval.end_pos, 5
    )

  def test_works_with_empty_extractions(self):
    doc = self._make_doc(_CSI_TEXT, [])
    result = postprocess.snap_to_structure(doc)
    # Should at least gap-fill.
    self.assertGreater(len(result.extractions), 0)

  def test_works_with_none_extractions(self):
    doc = data.AnnotatedDocument(
        document_id="test_doc",
        text=_CSI_TEXT,
        extractions=None,
    )
    result = postprocess.snap_to_structure(doc)
    self.assertGreater(len(result.extractions), 0)

  def test_coverage_threshold_controls_gap_fill(self):
    text = _CSI_TEXT
    markers = postprocess.parse_structure(text)
    letter = next(m for m in markers if m.marker_type == "letter")

    # Create an extraction covering most of the letter item.
    ext = data.Extraction(
        extraction_class="test",
        extraction_text=text[letter.pos : letter.content_end - 1],
        char_interval=data.CharInterval(
            start_pos=letter.pos, end_pos=letter.content_end - 1
        ),
    )
    doc = self._make_doc(text, [ext])

    # With high threshold, gap fill should still trigger for items
    # that have no coverage at all.
    result_high = postprocess.snap_to_structure(
        doc, extend_spans=False, coverage_threshold=0.99
    )
    result_low = postprocess.snap_to_structure(
        doc, extend_spans=False, coverage_threshold=0.01
    )
    # High threshold should produce more gap-fill extractions.
    self.assertGreaterEqual(
        len(result_high.extractions), len(result_low.extractions)
    )

  def test_custom_classifier(self):
    doc = self._make_doc(_CSI_TEXT, [])

    def custom_classifier(unused_marker):
      return "custom_class"

    result = postprocess.snap_to_structure(
        doc, extend_spans=False, classifier=custom_classifier
    )
    for ext in result.extractions:
      self.assertEqual(ext.extraction_class, "custom_class")

  def test_preserves_document_metadata(self):
    doc = data.AnnotatedDocument(
        document_id="my_doc_id",
        text=_CSI_TEXT,
        extractions=[],
        source_metadata={"source_type": "pdf", "pdf_path": "/test.pdf"},
    )
    result = postprocess.snap_to_structure(doc)
    self.assertEqual(result.document_id, "my_doc_id")
    self.assertEqual(result.source_metadata["source_type"], "pdf")
    self.assertEqual(result.source_metadata["pdf_path"], "/test.pdf")

  def test_empty_text_returns_copy(self):
    doc = data.AnnotatedDocument(
        document_id="empty",
        text="",
        extractions=[],
    )
    result = postprocess.snap_to_structure(doc)
    self.assertEmpty(result.extractions)
    self.assertEqual(result.text, "")

  def test_extractions_sorted_by_position(self):
    doc = self._make_doc(_CSI_TEXT, [])
    result = postprocess.snap_to_structure(doc)
    positions = [
        e.char_interval.start_pos
        for e in result.extractions
        if e.char_interval and e.char_interval.start_pos is not None
    ]
    self.assertEqual(positions, sorted(positions))

  def test_dedup_multiple_extractions_in_same_marker(self):
    """Two extractions in the same marker should produce one extended span."""
    text = _CSI_TEXT
    markers = postprocess.parse_structure(text)
    letter = next(m for m in markers if m.marker_type == "letter")

    # Two different extractions both inside the same letter marker.
    mid = (letter.pos + letter.content_end) // 2
    ext1 = data.Extraction(
        extraction_class="class_a",
        extraction_text=text[mid : mid + 5],
        char_interval=data.CharInterval(start_pos=mid, end_pos=mid + 5),
    )
    ext2 = data.Extraction(
        extraction_class="class_b",
        extraction_text=text[mid + 5 : mid + 10],
        char_interval=data.CharInterval(
            start_pos=mid + 5, end_pos=mid + 10
        ),
    )
    doc = self._make_doc(text, [ext1, ext2])
    result = postprocess.snap_to_structure(doc, gap_fill=False)

    # Both extend to the same marker boundaries; only the first should
    # be kept (dedup).
    extended = [
        e
        for e in result.extractions
        if e.char_interval.start_pos == letter.pos
        and e.char_interval.end_pos == letter.content_end
    ]
    self.assertLen(extended, 1)
    self.assertEqual(extended[0].extraction_class, "class_a")

  def test_extraction_spanning_multiple_markers_kept_original(self):
    """An extraction crossing marker boundaries should keep its original span."""
    text = _CSI_TEXT
    markers = postprocess.parse_structure(text)
    letters = [m for m in markers if m.marker_type == "letter"]
    self.assertGreater(len(letters), 1)

    # Span from middle of first letter to middle of second letter.
    start = (letters[0].pos + letters[0].content_end) // 2
    end = (letters[1].pos + letters[1].content_end) // 2
    ext = data.Extraction(
        extraction_class="cross_marker",
        extraction_text=text[start:end],
        char_interval=data.CharInterval(start_pos=start, end_pos=end),
    )
    doc = self._make_doc(text, [ext])
    result = postprocess.snap_to_structure(doc, gap_fill=False)

    # No single leaf marker contains both endpoints, so the extraction
    # should be kept with original boundaries (possibly snapped to a
    # parent section/part, which we skip for extend).
    self.assertLen(result.extractions, 1)

  def test_out_of_bounds_char_interval_clamped(self):
    """An extraction with end_pos beyond text length should not crash."""
    text = _CSI_TEXT
    markers = postprocess.parse_structure(text)
    letter = next(m for m in markers if m.marker_type == "letter")

    ext = data.Extraction(
        extraction_class="oob",
        extraction_text="out of bounds",
        char_interval=data.CharInterval(
            start_pos=letter.pos, end_pos=len(text) + 1000
        ),
    )
    doc = self._make_doc(text, [ext])
    # Should not raise.
    result = postprocess.snap_to_structure(doc)
    self.assertIsNotNone(result)

  def test_coverage_threshold_validation(self):
    """coverage_threshold outside [0, 1] should raise ValueError."""
    doc = self._make_doc(_CSI_TEXT, [])
    with self.assertRaises(ValueError):
      postprocess.snap_to_structure(doc, coverage_threshold=1.5)
    with self.assertRaises(ValueError):
      postprocess.snap_to_structure(doc, coverage_threshold=-0.1)

  def test_none_text_returns_empty(self):
    doc = data.AnnotatedDocument(
        document_id="none_text",
        text=None,
        extractions=[],
    )
    result = postprocess.snap_to_structure(doc)
    self.assertEmpty(result.extractions)

  def test_extraction_with_no_char_interval_preserved(self):
    """Extractions without char_interval pass through untouched."""
    ext = data.Extraction(
        extraction_class="no_interval",
        extraction_text="some text",
    )
    doc = self._make_doc(_CSI_TEXT, [ext])
    result = postprocess.snap_to_structure(doc, gap_fill=False)
    unanchored = [
        e for e in result.extractions if e.char_interval is None
    ]
    self.assertLen(unanchored, 1)
    self.assertEqual(unanchored[0].extraction_class, "no_interval")

  def test_boilerplate_not_gap_filled(self):
    """Boilerplate like 'END OF SECTION' should not be gap-filled."""
    text = """\
PART 1 GENERAL
1.01 SUMMARY
A.
Section includes: HVAC equipment.
B.
END OF SECTION
"""
    doc = self._make_doc(text, [])
    result = postprocess.snap_to_structure(doc, extend_spans=False)
    # Check that no extraction contains "END OF SECTION" as its main content.
    for ext in result.extractions:
      stripped = ext.extraction_text.strip()
      self.assertFalse(
          stripped == "END OF SECTION",
          f"Boilerplate 'END OF SECTION' should not be gap-filled, "
          f"but found extraction: {ext.extraction_text!r}",
      )

  def test_cross_marker_extraction_extended_to_union(self):
    """An extraction spanning two adjacent leaf markers extends to their union."""
    text = _CSI_TEXT
    markers = postprocess.parse_structure(text)
    letters = [m for m in markers if m.marker_type == "letter"]
    # Find two adjacent letter markers under the same section.
    adjacent = None
    for i in range(len(letters) - 1):
      if letters[i].section == letters[i + 1].section:
        adjacent = (letters[i], letters[i + 1])
        break
    self.assertIsNotNone(adjacent, "Need two adjacent letter markers")
    m1, m2 = adjacent

    # Create extraction spanning from middle of m1 to middle of m2.
    start = (m1.pos + m1.content_end) // 2
    end = (m2.pos + m2.content_end) // 2
    ext = data.Extraction(
        extraction_class="cross",
        extraction_text=text[start:end],
        char_interval=data.CharInterval(start_pos=start, end_pos=end),
    )
    doc = self._make_doc(text, [ext])
    result = postprocess.snap_to_structure(doc, gap_fill=False)

    self.assertLen(result.extractions, 1)
    result_ext = result.extractions[0]
    # Should be extended to cover both markers: from m1.pos to m2.content_end.
    self.assertEqual(result_ext.char_interval.start_pos, m1.pos)
    self.assertEqual(result_ext.char_interval.end_pos, m2.content_end)


  def test_idempotent(self):
    """Running snap_to_structure twice produces the same result."""
    doc = self._make_doc(_CSI_TEXT, [])
    result1 = postprocess.snap_to_structure(doc)
    result2 = postprocess.snap_to_structure(result1)

    self.assertLen(result2.extractions, len(result1.extractions))
    for e1, e2 in zip(result1.extractions, result2.extractions):
      self.assertEqual(e1.extraction_class, e2.extraction_class)
      self.assertEqual(
          e1.char_interval.start_pos, e2.char_interval.start_pos
      )
      self.assertEqual(
          e1.char_interval.end_pos, e2.char_interval.end_pos
      )

  def test_cross_section_union_constrained(self):
    """Overlapping markers from different sections should not be unioned."""
    text = _CSI_TEXT
    markers = postprocess.parse_structure(text)
    # Find the last letter of one section and first letter of next section.
    letters = [m for m in markers if m.marker_type == "letter"]
    cross_pair = None
    for i in range(len(letters) - 1):
      if letters[i].section != letters[i + 1].section:
        cross_pair = (letters[i], letters[i + 1])
        break

    if cross_pair is None:
      return  # Can't test if no cross-section boundary exists.

    m1, m2 = cross_pair
    # Create extraction spanning across the section boundary.
    start = (m1.pos + m1.content_end) // 2
    end = (m2.pos + m2.content_end) // 2
    ext = data.Extraction(
        extraction_class="cross_section",
        extraction_text=text[start:end],
        char_interval=data.CharInterval(start_pos=start, end_pos=end),
    )
    doc = self._make_doc(text, [ext])
    result = postprocess.snap_to_structure(doc, gap_fill=False)

    # The result should NOT span from m1.pos to m2.content_end
    # (that would cross sections). It should either keep original
    # or snap to same-section markers only.
    self.assertLen(result.extractions, 1)
    result_ext = result.extractions[0]
    if result_ext.char_interval.start_pos != start:
      # It was extended — verify it doesn't cross sections.
      ext_section_start = None
      ext_section_end = None
      for m in markers:
        if m.marker_type != "section":
          continue
        if m.pos <= result_ext.char_interval.start_pos:
          ext_section_start = m.section
        if m.pos <= result_ext.char_interval.end_pos:
          ext_section_end = m.section
      if ext_section_start and ext_section_end:
        self.assertEqual(ext_section_start, ext_section_end)

  def test_mounting_req_reachable(self):
    """mounting_req should be reachable via its unique keywords."""
    marker = postprocess.StructuralMarker(
        pos=0,
        end=3,
        content_end=50,
        level=2,
        marker_type="letter",
        label="A",
        content="Use vibration isolation bracket for all units.",
        section="3.01 INSTALLATION",
        parent_section="PART 3 EXECUTION",
    )
    self.assertEqual(
        postprocess.classify_csi_item(marker), "mounting_req"
    )

  def test_set_keyword_not_false_positive(self):
    """'set' was removed from installation_req to avoid false positives."""
    marker = postprocess.StructuralMarker(
        pos=0,
        end=3,
        content_end=50,
        level=2,
        marker_type="letter",
        label="A",
        content="Verify temperature set point is correct.",
        section="3.02 TESTING",
        parent_section="PART 3 EXECUTION",
    )
    result = postprocess.classify_csi_item(marker)
    # "set point" should NOT trigger installation_req.
    self.assertNotEqual(result, "installation_req")


  def test_number_reset_under_new_parent_letter(self):
    """Numbers that validly reset under new parent letters are NOT filtered."""
    text = """\
PART 1 GENERAL
1.01 SUMMARY
A.
Content A.
1.
Sub-item one.
2.
Sub-item two.
B.
Content B.
1.
Sub-item one under B.
"""
    markers = postprocess.parse_structure(text)
    numbers = [m for m in markers if m.marker_type == "number"]
    labels = [m.label for m in numbers]
    # All three numbers should be kept: A.1, A.2, B.1.
    self.assertLen(numbers, 3)
    self.assertEqual(labels, ["1", "2", "1"])

  def test_content_end_recalculated_after_filtering(self):
    """When a letter marker is filtered out, content_end values are rebuilt."""
    text = """\
PART 1 GENERAL
1.01 SUMMARY
A.
First item.
C.
Third item.
B.
This B is out of sequence.
D.
Fourth item.
"""
    markers = postprocess.parse_structure(text)
    letters = [m for m in markers if m.marker_type == "letter"]
    labels = [m.label for m in letters]
    # B(2) < C(3) fails sequence check, so B is removed.
    self.assertEqual(labels, ["A", "C", "D"])
    c_marker = letters[1]
    d_marker = letters[2]
    # C's content_end should chain to D's pos (no gap from removed B).
    self.assertEqual(c_marker.content_end, d_marker.pos)
    # C's content should absorb text from the removed B marker.
    self.assertIn("out of sequence", c_marker.content)

  def test_content_end_chain_intact_after_filtering(self):
    """All markers chain content_end -> next pos after filtering."""
    text = """\
PART 1 GENERAL
1.01 SUMMARY
A.
First item.
C.
Third item.
B.
False positive removed.
D.
Fourth item.
"""
    markers = postprocess.parse_structure(text)
    # Verify the content_end chain is intact after B is removed.
    for i in range(len(markers) - 1):
      self.assertEqual(
          markers[i].content_end,
          markers[i + 1].pos,
          f"Gap between marker {markers[i].label!r} (content_end="
          f"{markers[i].content_end}) and marker {markers[i+1].label!r}"
          f" (pos={markers[i+1].pos})",
      )
    # Last marker should extend to end of text.
    self.assertEqual(markers[-1].content_end, len(text))

  def test_gap_fill_skips_marker_entirely_within_header(self):
    """A marker whose content is entirely within a header produces no extraction."""
    text = """\
PART 1 GENERAL
1.01 SUMMARY
A.
--- header start ---
Content entirely in header.
--- header end ---
B.
Content after header.
"""
    header_pattern = r"--- header start ---.*?--- header end ---"
    doc = self._make_doc(text, [])
    result = postprocess.snap_to_structure(
        doc,
        extend_spans=False,
        page_header_pattern=re.compile(header_pattern, re.DOTALL),
    )
    # B should get gap-filled; A's content is entirely in the header
    # so clipping produces only the marker label (or empty), which should
    # either be skipped or produce minimal content.
    for ext in result.extractions:
      self.assertNotIn("Content entirely in header", ext.extraction_text)


class SequenceValidationTest(absltest.TestCase):

  def test_is_sequential_letters(self):
    self.assertTrue(
        postprocess._is_sequential_label("A", "B", "letter")
    )
    self.assertTrue(
        postprocess._is_sequential_label("Z", "AA", "letter")
    )
    self.assertFalse(
        postprocess._is_sequential_label("C", "A", "letter")
    )

  def test_is_sequential_numbers(self):
    self.assertTrue(
        postprocess._is_sequential_label("1", "2", "number")
    )
    self.assertTrue(
        postprocess._is_sequential_label("1", "5", "number")
    )
    self.assertFalse(
        postprocess._is_sequential_label("5", "2", "number")
    )


class ParseSectionPartTest(absltest.TestCase):

  def test_parses_section_1(self):
    self.assertEqual(postprocess._parse_section_part("1.01 SUMMARY"), 1)

  def test_parses_section_2(self):
    self.assertEqual(postprocess._parse_section_part("2.05 EQUIPMENT"), 2)

  def test_parses_section_3(self):
    self.assertEqual(postprocess._parse_section_part("3.01 INSTALLATION"), 3)

  def test_parses_section_10(self):
    self.assertEqual(postprocess._parse_section_part("10.01 SPECIALTIES"), 10)

  def test_returns_none_for_no_section(self):
    self.assertIsNone(postprocess._parse_section_part("SUMMARY"))

  def test_returns_none_for_empty(self):
    self.assertIsNone(postprocess._parse_section_part(""))


class CsiClassEnumTest(absltest.TestCase):

  def test_is_str_subclass(self):
    self.assertIsInstance(postprocess.CsiClass.SUBMITTAL, str)

  def test_equals_plain_string(self):
    self.assertEqual(postprocess.CsiClass.SUBMITTAL, "submittal")
    self.assertEqual(postprocess.CsiClass.FAN_SPEC, "fan_spec")
    self.assertEqual(postprocess.CsiClass.UNCLASSIFIED, "unclassified")

  def test_all_keyword_classes_have_members(self):
    # Every key used in _SECTION_*_KEYWORDS should be a valid CsiClass.
    all_keyword_keys = set()
    for d in (
        postprocess._SECTION_1_KEYWORDS,
        postprocess._SECTION_2_KEYWORDS,
        postprocess._SECTION_3_KEYWORDS,
    ):
      all_keyword_keys.update(d.keys())
    for key in all_keyword_keys:
      self.assertIsInstance(key, postprocess.CsiClass)

  def test_fallback_members_exist(self):
    self.assertEqual(postprocess.CsiClass.GENERAL_ITEM, "general_item")
    self.assertEqual(postprocess.CsiClass.PRODUCT_SPEC, "product_spec")
    self.assertEqual(postprocess.CsiClass.EXECUTION_ITEM, "execution_item")

  def test_classify_returns_enum(self):
    marker = postprocess.StructuralMarker(
        pos=0, end=3, content_end=50, level=2,
        marker_type="letter", label="A",
        content="Submit product data.",
        section="1.02 SUBMITTALS",
        parent_section="PART 1 GENERAL",
    )
    result = postprocess.classify_csi_item(marker)
    self.assertIsInstance(result, postprocess.CsiClass)
    self.assertEqual(result, postprocess.CsiClass.SUBMITTAL)

  def test_json_serializable(self):
    import json
    dumped = json.dumps({"class": postprocess.CsiClass.SUBMITTAL})
    self.assertIn("submittal", dumped)


class RequirementStrengthTest(absltest.TestCase):

  def test_shall_parsed(self):
    result = postprocess._parse_requirement_strength(
        "Motor shall be 1/4 HP."
    )
    self.assertEqual(result, postprocess.RequirementStrength.SHALL)

  def test_must_parsed(self):
    result = postprocess._parse_requirement_strength(
        "Contractor must provide equipment."
    )
    self.assertEqual(result, postprocess.RequirementStrength.MUST)

  def test_should_parsed(self):
    result = postprocess._parse_requirement_strength(
        "Equipment should be UL listed."
    )
    self.assertEqual(result, postprocess.RequirementStrength.SHOULD)

  def test_may_parsed(self):
    result = postprocess._parse_requirement_strength(
        "Manufacturer may substitute equivalent."
    )
    self.assertEqual(result, postprocess.RequirementStrength.MAY)

  def test_strongest_wins(self):
    # "shall" is stronger than "may".
    result = postprocess._parse_requirement_strength(
        "Equipment shall be installed and may be tested."
    )
    self.assertEqual(result, postprocess.RequirementStrength.SHALL)

  def test_case_insensitive(self):
    result = postprocess._parse_requirement_strength(
        "Motor SHALL be direct drive."
    )
    self.assertEqual(result, postprocess.RequirementStrength.SHALL)

  def test_word_boundary(self):
    # "shallot" should not match "shall".
    result = postprocess._parse_requirement_strength(
        "Serve shallot on the side."
    )
    self.assertIsNone(result)

  def test_none_when_absent(self):
    result = postprocess._parse_requirement_strength(
        "Provide access panel for equipment."
    )
    self.assertIsNone(result)

  def test_is_str_subclass(self):
    self.assertIsInstance(postprocess.RequirementStrength.SHALL, str)
    self.assertEqual(postprocess.RequirementStrength.SHALL, "shall")


class BuildStructuralAttributesTest(absltest.TestCase):

  def _make_marker(self, **kwargs):
    defaults = dict(
        pos=0, end=3, content_end=50, level=2,
        marker_type="letter", label="A",
        content="Motor shall be 1/4 HP.",
        section="2.02 EQUIPMENT",
        parent_section="PART 2 PRODUCTS",
    )
    defaults.update(kwargs)
    return postprocess.StructuralMarker(**defaults)

  def test_basic_enrichment(self):
    marker = self._make_marker()
    attrs = postprocess._build_structural_attributes(marker)
    self.assertEqual(attrs["section"], "2.02 EQUIPMENT")
    self.assertEqual(attrs["parent_section"], "PART 2 PRODUCTS")
    self.assertEqual(attrs["section_number"], "2.02")
    self.assertEqual(attrs["section_title"], "EQUIPMENT")
    self.assertEqual(attrs["csi_part"], "2")
    self.assertEqual(attrs["marker_label"], "A")
    self.assertEqual(attrs["requirement_strength"], "shall")

  def test_preserves_existing_keys(self):
    marker = self._make_marker()
    existing = {"custom_key": "custom_val", "section": "OVERRIDE"}
    attrs = postprocess._build_structural_attributes(marker, existing)
    # Existing keys are not overwritten.
    self.assertEqual(attrs["custom_key"], "custom_val")
    self.assertEqual(attrs["section"], "OVERRIDE")
    # New keys are added.
    self.assertIn("section_number", attrs)

  def test_no_strength_when_absent(self):
    marker = self._make_marker(content="Provide access panel.")
    attrs = postprocess._build_structural_attributes(marker)
    self.assertNotIn("requirement_strength", attrs)

  def test_no_section_number_when_empty(self):
    marker = self._make_marker(section="")
    attrs = postprocess._build_structural_attributes(marker)
    self.assertNotIn("section_number", attrs)
    self.assertNotIn("section_title", attrs)

  def test_no_csi_part_when_no_parent(self):
    marker = self._make_marker(parent_section="")
    attrs = postprocess._build_structural_attributes(marker)
    self.assertNotIn("csi_part", attrs)


class AttributeKeyConstantsTest(absltest.TestCase):

  def test_section_constant(self):
    self.assertEqual(postprocess.ATTR_SECTION, "section")

  def test_parent_section_constant(self):
    self.assertEqual(postprocess.ATTR_PARENT_SECTION, "parent_section")

  def test_section_number_constant(self):
    self.assertEqual(postprocess.ATTR_SECTION_NUMBER, "section_number")

  def test_section_title_constant(self):
    self.assertEqual(postprocess.ATTR_SECTION_TITLE, "section_title")

  def test_csi_part_constant(self):
    self.assertEqual(postprocess.ATTR_CSI_PART, "csi_part")

  def test_marker_label_constant(self):
    self.assertEqual(postprocess.ATTR_MARKER_LABEL, "marker_label")

  def test_requirement_strength_constant(self):
    self.assertEqual(
        postprocess.ATTR_REQUIREMENT_STRENGTH, "requirement_strength"
    )


class ExtendedExtractionAttributesTest(absltest.TestCase):

  def _make_doc(self, text, extractions):
    return data.AnnotatedDocument(
        document_id="test_doc",
        text=text,
        extractions=extractions,
    )

  def test_extended_extraction_gets_structural_attributes(self):
    """Extended (snapped) extractions now get structural metadata."""
    text = _CSI_TEXT
    markers = postprocess.parse_structure(text)
    letter = next(m for m in markers if m.marker_type == "letter")
    mid = (letter.pos + letter.content_end) // 2

    ext = data.Extraction(
        extraction_class="test_class",
        extraction_text=text[mid : mid + 10],
        char_interval=data.CharInterval(start_pos=mid, end_pos=mid + 10),
    )
    doc = self._make_doc(text, [ext])
    result = postprocess.snap_to_structure(doc, gap_fill=False)

    result_ext = result.extractions[0]
    self.assertIsNotNone(result_ext.attributes)
    self.assertIn("section", result_ext.attributes)
    self.assertIn("parent_section", result_ext.attributes)
    self.assertIn("marker_label", result_ext.attributes)

  def test_gap_fill_parses_requirement_strength(self):
    """Gap-filled extraction for 'shall' content has requirement_strength."""
    # The _CSI_TEXT has "Motor shall be 1/4 HP." under 2.02 EQUIPMENT.
    doc = self._make_doc(_CSI_TEXT, [])
    result = postprocess.snap_to_structure(doc, extend_spans=False)

    # Find the extraction that contains "shall".
    shall_exts = [
        e for e in result.extractions
        if e.attributes and "shall" in (e.extraction_text or "").lower()
    ]
    self.assertGreater(len(shall_exts), 0)
    for ext in shall_exts:
      self.assertEqual(
          ext.attributes.get("requirement_strength"), "shall"
      )

  def test_gap_fill_has_section_number(self):
    """Gap-filled extractions have parsed section_number."""
    doc = self._make_doc(_CSI_TEXT, [])
    result = postprocess.snap_to_structure(doc, extend_spans=False)

    # All gap-filled extractions under numbered sections should have
    # section_number.
    for ext in result.extractions:
      section = ext.attributes.get("section", "")
      if section and "." in section.split()[0] if section.split() else False:
        self.assertIn("section_number", ext.attributes)

  def test_gap_fill_has_csi_part(self):
    """Gap-filled extractions under PART headers have csi_part."""
    doc = self._make_doc(_CSI_TEXT, [])
    result = postprocess.snap_to_structure(doc, extend_spans=False)

    for ext in result.extractions:
      parent = ext.attributes.get("parent_section", "")
      if parent and "PART" in parent:
        self.assertIn("csi_part", ext.attributes)


if __name__ == "__main__":
  absltest.main()
