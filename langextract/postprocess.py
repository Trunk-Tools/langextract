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

"""Structural snap-to-structure post-processing for LLM extractions.

Extends LLM extraction spans to structural item boundaries and gap-fills
missed structural items, improving text coverage on dense structured
documents like CSI-format construction specifications.
"""

from __future__ import annotations

from collections.abc import Callable
import dataclasses
import enum
import re
from langextract.core import data


__all__ = [
    "CsiClass",
    "RequirementStrength",
    "ATTR_SECTION",
    "ATTR_PARENT_SECTION",
    "ATTR_SECTION_NUMBER",
    "ATTR_SECTION_TITLE",
    "ATTR_CSI_PART",
    "ATTR_MARKER_LABEL",
    "ATTR_REQUIREMENT_STRENGTH",
    "StructuralMarker",
    "parse_structure",
    "classify_csi_item",
    "snap_to_structure",
]


class CsiClass(str, enum.Enum):
  """Typed classification taxonomy for CSI specification items."""

  # Part 1 — General
  SCOPE_ITEM = "scope_item"
  RELATED_SECTION = "related_section"
  STANDARD = "standard"
  SUBMITTAL = "submittal"
  QUALITY_REQ = "quality_req"
  WARRANTY = "warranty"
  DELIVERY_REQ = "delivery_req"
  MAINTENANCE_DATA = "maintenance_data"

  # Part 2 — Products
  MANUFACTURER = "manufacturer"
  ENCLOSURE_SPEC = "enclosure_spec"
  FINISH_SPEC = "finish_spec"
  MATERIAL_SPEC = "material_spec"
  FAN_SPEC = "fan_spec"
  MOTOR_SPEC = "motor_spec"
  CONTROLS_SPEC = "controls_spec"
  FILTER_SPEC = "filter_spec"
  AIRFLOW_SPEC = "airflow_spec"
  ELECTRICAL_SPEC = "electrical_spec"
  REFRIGERANT_SPEC = "refrigerant_spec"
  DRAIN_SPEC = "drain_spec"
  DAMPER_SPEC = "damper_spec"
  DUCT_SPEC = "duct_spec"
  INSULATION_SPEC = "insulation_spec"
  ACCESSORY_SPEC = "accessory_spec"

  # Part 3 — Execution
  EXAMINATION_REQ = "examination_req"
  INSTALLATION_REQ = "installation_req"
  MOUNTING_REQ = "mounting_req"
  TEST_LEAK = "test_leak"
  TEST_OPERATIONAL = "test_operational"
  CLEANING_REQ = "cleaning_req"
  CLOSEOUT_REQ = "closeout_req"

  # Fallbacks
  GENERAL_ITEM = "general_item"
  PRODUCT_SPEC = "product_spec"
  EXECUTION_ITEM = "execution_item"

  # No context available
  UNCLASSIFIED = "unclassified"


class RequirementStrength(str, enum.Enum):
  """Compliance obligation levels parsed from specification text."""

  SHALL = "shall"
  MUST = "must"
  SHOULD = "should"
  MAY = "may"


# Attribute key constants.
ATTR_SECTION = "section"
ATTR_PARENT_SECTION = "parent_section"
ATTR_SECTION_NUMBER = "section_number"
ATTR_SECTION_TITLE = "section_title"
ATTR_CSI_PART = "csi_part"
ATTR_MARKER_LABEL = "marker_label"
ATTR_REQUIREMENT_STRENGTH = "requirement_strength"


@dataclasses.dataclass(frozen=True)
class StructuralMarker:
  """A parsed structural item from a document.

  Attributes:
    pos: Start position of the marker in the text.
    end: End position of the marker label (after the label text).
    content_end: Start of the next marker (= extent of this item's content).
    level: Hierarchy depth (0=part, 1=section, 2=letter, 3=number,
      4=subletter, 5=numparen).
    marker_type: Type string: 'part', 'section', 'letter', 'number',
      'subletter', 'numparen'.
    label: The marker label text (e.g., "PART 1 GENERAL", "A", "1").
    content: Cleaned text content after the marker.
    section: Current section context (e.g., "1.01 SUMMARY").
    parent_section: Parent part context (e.g., "PART 1 GENERAL").
  """

  pos: int
  end: int
  content_end: int
  level: int
  marker_type: str
  label: str
  content: str
  section: str
  parent_section: str


# Structural patterns for CSI-format specifications.
# Order matters: more specific patterns first.
_STRUCTURAL_PATTERNS: list[tuple[re.Pattern[str], int, str]] = [
    # Level 0: PART headers (e.g., "PART 1 GENERAL")
    (re.compile(r"^(PART\s+\d+)\s+(.+)$", re.MULTILINE), 0, "part"),
    # Level 1: Section numbers (e.g., "1.01 SUMMARY")
    (re.compile(r"^(\d+\.\d+)\s+(.+)$", re.MULTILINE), 1, "section"),
    # Level 2: Uppercase letter items — single (A.) or multi-letter (AA.)
    (re.compile(r"^([A-Z]{1,2})\.\n", re.MULTILINE), 2, "letter"),
    # Level 3: Numbered items (e.g., "1.\n") — exclude decimal like "1.01"
    (re.compile(r"^(\d+)\.\n", re.MULTILINE), 3, "number"),
    # Level 4: Lowercase letter items — single (a.) or multi-letter (aa.)
    (re.compile(r"^([a-z]{1,2})\.\n", re.MULTILINE), 4, "subletter"),
    # Level 5: Number with paren (e.g., "1)\n")
    (re.compile(r"^(\d+)\)\n", re.MULTILINE), 5, "numparen"),
]


def _is_sequential_label(prev_label: str, cur_label: str, marker_type: str) -> bool:
  """Checks if cur_label follows prev_label in expected sequence.

  For letters: A->B->...->Z->AA->AB etc.
  For numbers: 1->2->3 etc. (gaps allowed, but not decreasing).
  """
  if marker_type in ("letter", "subletter"):
    # Convert letter labels to ordinal: A=1, B=2, ..., Z=26, AA=27, etc.
    def _letter_ord(s: str) -> int:
      val = 0
      for ch in s.upper():
        val = val * 26 + (ord(ch) - ord("A") + 1)
      return val
    return _letter_ord(cur_label) > _letter_ord(prev_label)
  elif marker_type in ("number", "numparen"):
    try:
      return int(cur_label) >= int(prev_label)
    except ValueError:
      return True
  return True


def _validate_sequence(
    markers: list[StructuralMarker],
) -> list[StructuralMarker]:
  """Filters out-of-sequence letter markers that are likely false positives.

  Within each section, letter markers should follow A, B, C... order.
  Markers that break the sequence are removed.

  Only letter markers (level 2) are validated. Deeper levels (number,
  subletter, numparen) reset under each parent letter marker and cannot
  be correctly validated without parent tracking.
  """
  # Group letter markers by section.
  groups: dict[tuple[str, str], list[StructuralMarker]] = {}
  for m in markers:
    if m.marker_type != "letter":
      continue
    key = (m.section, m.marker_type)
    groups.setdefault(key, []).append(m)

  # Find out-of-sequence markers to remove.
  remove_positions: set[int] = set()
  for group_markers in groups.values():
    if len(group_markers) <= 1:
      continue
    # Compare each marker against the last surviving (non-removed) marker,
    # not just the immediately preceding one. This prevents cascading
    # false keeps when a removed marker inflates the comparison baseline.
    last_valid = group_markers[0]
    for i in range(1, len(group_markers)):
      cur = group_markers[i]
      if not _is_sequential_label(last_valid.label, cur.label, cur.marker_type):
        remove_positions.add(cur.pos)
      else:
        last_valid = cur

  if not remove_positions:
    return markers
  return [m for m in markers if m.pos not in remove_positions]


def _in_header_range(
    pos: int, header_ranges: list[tuple[int, int]]
) -> bool:
  """Returns True if pos falls within any header range."""
  for start, end in header_ranges:
    if start <= pos < end:
      return True
  return False


def _find_header_ranges(
    text: str, page_header_pattern: str | re.Pattern[str]
) -> list[tuple[int, int]]:
  """Finds all header ranges matching the pattern."""
  if isinstance(page_header_pattern, str):
    page_header_pattern = re.compile(page_header_pattern, re.MULTILINE)
  return [
      (m.start(), m.end()) for m in page_header_pattern.finditer(text)
  ]


def parse_structure(
    text: str,
    page_header_pattern: str | re.Pattern[str] | None = None,
) -> list[StructuralMarker]:
  """Parses CSI-format structural markers from text.

  Args:
    text: The document text to parse.
    page_header_pattern: Optional regex pattern matching page header regions
      to skip. Markers inside header regions are excluded.

  Returns:
    A sorted list of StructuralMarker instances.
  """
  header_ranges: list[tuple[int, int]] = []
  if page_header_pattern is not None:
    header_ranges = _find_header_ranges(text, page_header_pattern)

  # Collect all raw matches.
  raw_markers: list[tuple[int, int, int, str, str]] = []
  for pattern, level, marker_type in _STRUCTURAL_PATTERNS:
    for m in pattern.finditer(text):
      pos = m.start()
      if _in_header_range(pos, header_ranges):
        continue
      label = m.group(1)
      end = m.end()
      raw_markers.append((pos, end, level, marker_type, label))

  # Sort by position.
  raw_markers.sort(key=lambda x: x[0])

  # Deduplicate: if two markers start at the same position, keep the one
  # encountered first (lower level index = broader match like "1.01" over "1").
  deduped: list[tuple[int, int, int, str, str]] = []
  seen_positions: set[int] = set()
  for pos, end, level, marker_type, label in raw_markers:
    if pos in seen_positions:
      continue
    seen_positions.add(pos)
    deduped.append((pos, end, level, marker_type, label))

  # Build StructuralMarker objects with content_end and context.
  markers: list[StructuralMarker] = []
  current_part = ""
  current_section = ""

  for i, (pos, end, level, marker_type, label) in enumerate(deduped):
    # content_end = start of next marker, or end of text.
    if i + 1 < len(deduped):
      content_end = deduped[i + 1][0]
    else:
      content_end = len(text)

    # Extract content text (from end of marker label to content_end).
    content = text[end:content_end].strip()

    # Update context tracking.
    if marker_type == "part":
      # For part markers, reconstruct full label from match.
      pat = _STRUCTURAL_PATTERNS[0][0]
      m = pat.search(text[pos:])
      if m:
        current_part = f"{m.group(1)} {m.group(2)}"
      current_section = ""
    elif marker_type == "section":
      pat = _STRUCTURAL_PATTERNS[1][0]
      m = pat.search(text[pos:])
      if m:
        current_section = f"{m.group(1)} {m.group(2)}"

    markers.append(StructuralMarker(
        pos=pos,
        end=end,
        content_end=content_end,
        level=level,
        marker_type=marker_type,
        label=label,
        content=content,
        section=current_section,
        parent_section=current_part,
    ))

  validated = _validate_sequence(markers)

  # Recalculate content_end and content after sequence filtering, since
  # removing markers leaves gaps in the content_end chain.
  if len(validated) < len(markers):
    rebuilt: list[StructuralMarker] = []
    for i, m in enumerate(validated):
      if i + 1 < len(validated):
        new_content_end = validated[i + 1].pos
      else:
        new_content_end = len(text)
      if new_content_end != m.content_end:
        new_content = text[m.end:new_content_end].strip()
        m = dataclasses.replace(
            m, content_end=new_content_end, content=new_content
        )
      rebuilt.append(m)
    return rebuilt

  return validated


def _clip_span(
    start: int,
    end: int,
    header_ranges: list[tuple[int, int]],
) -> list[tuple[int, int]]:
  """Splits a span around page header regions.

  Returns sub-spans that exclude headers. If the span doesn't overlap
  any headers, returns [(start, end)].

  Args:
    start: Start of the span.
    end: End of the span.
    header_ranges: Sorted list of (start, end) tuples for header regions.

  Returns:
    List of (start, end) sub-spans excluding headers.
  """
  if not header_ranges:
    return [(start, end)]

  result: list[tuple[int, int]] = []
  cursor = start

  for h_start, h_end in header_ranges:
    if h_end <= cursor:
      continue
    if h_start >= end:
      break
    # Add the part before the header.
    if cursor < h_start:
      result.append((cursor, min(h_start, end)))
    cursor = max(cursor, h_end)

  # Add remaining part after last header.
  if cursor < end:
    result.append((cursor, end))

  return result


# Keyword mappings for CSI classification.
# Keywords are matched with word boundaries (\b) to avoid false positives
# like "pan" matching "panel" or "set" matching "offset".
_SECTION_1_KEYWORDS: dict[CsiClass, list[str]] = {
    CsiClass.SCOPE_ITEM: ["scope", "work included", "work not included"],
    CsiClass.RELATED_SECTION: [
        "related",
        "section includes",
        "sections",
        "reference",
    ],
    CsiClass.STANDARD: [
        "astm",
        "ansi",
        "nfpa",
        "ashrae",
        "ul",
        "nema",
        "smacna",
        "ari",
    ],
    CsiClass.SUBMITTAL: ["submittal", "shop drawing", "product data", "sample"],
    CsiClass.QUALITY_REQ: [
        "quality",
        "qualifications",
        "qualification",
        "regulatory",
    ],
    CsiClass.WARRANTY: ["warranty", "guarantee"],
    CsiClass.DELIVERY_REQ: ["delivery", "storage", "handling", "protection"],
    CsiClass.MAINTENANCE_DATA: ["maintenance", "operation", "manual"],
}

_SECTION_2_KEYWORDS: dict[CsiClass, list[str]] = {
    CsiClass.MANUFACTURER: ["manufacturer", "basis of design", "acceptable"],
    CsiClass.ENCLOSURE_SPEC: [
        "enclosure",
        "cabinet",
        "casing",
        "housing",
    ],
    CsiClass.FINISH_SPEC: ["finish", "coating", "paint", "powder coat"],
    CsiClass.MATERIAL_SPEC: [
        "material",
        "gauge",
        "steel",
        "aluminum",
        "copper",
        "stainless",
    ],
    CsiClass.FAN_SPEC: ["fan", "impeller", "blower", "wheel", "blade"],
    CsiClass.MOTOR_SPEC: ["motor", "horsepower", "hp", "rpm", "speed"],
    CsiClass.CONTROLS_SPEC: [
        "control",
        "thermostat",
        "sensor",
        "bms",
        "ddc",
        "vfd",
        "variable frequency",
    ],
    CsiClass.FILTER_SPEC: ["filter", "merv", "hepa", "media"],
    CsiClass.AIRFLOW_SPEC: [
        "airflow",
        "cfm",
        "air flow",
        "capacity",
        "btu",
        "tonnage",
    ],
    CsiClass.ELECTRICAL_SPEC: [
        "electrical",
        "voltage",
        "wiring",
        "disconnect",
        "circuit",
    ],
    CsiClass.REFRIGERANT_SPEC: ["refrigerant", "r-410a", "r-22", "charge"],
    CsiClass.DRAIN_SPEC: ["drain", "condensate", "pan"],
    CsiClass.DAMPER_SPEC: ["damper", "louver"],
    CsiClass.DUCT_SPEC: ["duct", "ductwork", "plenum", "collar"],
    CsiClass.INSULATION_SPEC: ["insulation", "thermal", "acoustic", "lining"],
    CsiClass.ACCESSORY_SPEC: ["accessor", "option"],
}

_SECTION_3_KEYWORDS: dict[CsiClass, list[str]] = {
    CsiClass.EXAMINATION_REQ: [
        "examination",
        "inspect",
        "verify",
        "condition",
    ],
    CsiClass.INSTALLATION_REQ: [
        "install",
        "mount",
        "connect",
        "support",
        "hang",
        "place",
    ],
    CsiClass.MOUNTING_REQ: ["bracket", "anchor", "suspend", "curb"],
    CsiClass.TEST_LEAK: ["leak", "pressure test", "seal"],
    CsiClass.TEST_OPERATIONAL: [
        "test",
        "commission",
        "start-up",
        "startup",
        "balance",
        "perform",
    ],
    CsiClass.CLEANING_REQ: [
        "clean",
        "flush",
        "debris",
        "protect",
    ],
    CsiClass.CLOSEOUT_REQ: [
        "closeout",
        "as-built",
        "record",
        "training",
        "demonstration",
    ],
}


def _compile_keyword_patterns(
    keywords: dict[CsiClass, list[str]],
) -> list[tuple[CsiClass, re.Pattern[str]]]:
  """Pre-compiles keyword lists into word-boundary regex patterns.

  Each class gets a single compiled pattern that matches any of its
  keywords with word boundaries.
  """
  compiled = []
  for cls, kws in keywords.items():
    # Escape keywords for regex, join with | for alternation.
    escaped = [re.escape(kw) for kw in kws]
    pattern = re.compile(
        r"\b(?:" + "|".join(escaped) + r")\b", re.IGNORECASE
    )
    compiled.append((cls, pattern))
  return compiled


_COMPILED_SECTION_1 = _compile_keyword_patterns(_SECTION_1_KEYWORDS)
_COMPILED_SECTION_2 = _compile_keyword_patterns(_SECTION_2_KEYWORDS)
_COMPILED_SECTION_3 = _compile_keyword_patterns(_SECTION_3_KEYWORDS)

# Boilerplate patterns to skip during gap-fill.
_BOILERPLATE_PATTERN = re.compile(
    r"^\s*(?:end\s+of\s+(?:section|part)|page\s+\d+|\d+\s*$)\s*$",
    re.IGNORECASE,
)


def _parse_section_part(section: str) -> int | None:
  """Extracts the integer part number from a section string like '2.01 EQUIPMENT'.

  Returns 1, 2, or 3 (the PART number derived from the section number),
  or None if no section number is found.
  """
  for token in section.split():
    if "." in token:
      head = token.split(".")[0]
      if head.isdigit():
        return int(head)
  return None


# Ordered strongest-first so _parse_requirement_strength returns the strongest.
_REQUIREMENT_STRENGTH_ORDER = [
    (re.compile(r"\bshall\b", re.IGNORECASE), RequirementStrength.SHALL),
    (re.compile(r"\bmust\b", re.IGNORECASE), RequirementStrength.MUST),
    (re.compile(r"\bshould\b", re.IGNORECASE), RequirementStrength.SHOULD),
    (re.compile(r"\bmay\b", re.IGNORECASE), RequirementStrength.MAY),
]


def _parse_requirement_strength(text: str) -> RequirementStrength | None:
  """Parses the strongest requirement obligation from text.

  Looks for shall/must/should/may with word boundaries. Returns the
  strongest found (shall > must > should > may), or None if absent.
  """
  for pattern, strength in _REQUIREMENT_STRENGTH_ORDER:
    if pattern.search(text):
      return strength
  return None


_SECTION_NUMBER_RE = re.compile(r"^(\d+\.\d+)\s+(.+)$")
_CSI_PART_RE = re.compile(r"PART\s+(\d+)")


def _build_structural_attributes(
    marker: StructuralMarker,
    existing_attrs: dict[str, str | list[str]] | None = None,
) -> dict[str, str | list[str]]:
  """Builds enriched structural attributes from a marker.

  Merges structural context into an attributes dict without overwriting
  existing keys.

  Args:
    marker: The StructuralMarker to extract context from.
    existing_attrs: Optional existing attributes to preserve.

  Returns:
    A new dict with structural attributes merged in.
  """
  attrs: dict[str, str | list[str]] = dict(existing_attrs) if existing_attrs else {}

  def _set_if_absent(key: str, value: str) -> None:
    if key not in attrs and value:
      attrs[key] = value

  _set_if_absent(ATTR_SECTION, marker.section)
  _set_if_absent(ATTR_PARENT_SECTION, marker.parent_section)

  # Parse section_number and section_title from "2.02 EQUIPMENT".
  if marker.section:
    m = _SECTION_NUMBER_RE.match(marker.section)
    if m:
      _set_if_absent(ATTR_SECTION_NUMBER, m.group(1))
      _set_if_absent(ATTR_SECTION_TITLE, m.group(2))

  # Parse csi_part from "PART 2 PRODUCTS".
  if marker.parent_section:
    m = _CSI_PART_RE.search(marker.parent_section)
    if m:
      _set_if_absent(ATTR_CSI_PART, m.group(1))

  _set_if_absent(ATTR_MARKER_LABEL, marker.label)

  # Parse requirement strength from content.
  strength = _parse_requirement_strength(marker.content)
  if strength is not None:
    _set_if_absent(ATTR_REQUIREMENT_STRENGTH, strength.value)

  return attrs


def classify_csi_item(marker: StructuralMarker) -> CsiClass:
  """Default keyword-based classifier for CSI specification items.

  Uses section context and content keywords to assign a classification
  string. Keywords are matched with word boundaries to avoid false
  positives (e.g., "pan" won't match "panel").

  Args:
    marker: The StructuralMarker to classify.

  Returns:
    A CsiClass enum member (e.g., CsiClass.SUBMITTAL, CsiClass.FAN_SPEC).
  """
  content = marker.content
  section = marker.section

  # Determine which keyword set to use based on section number.
  part_num = _parse_section_part(section)

  if part_num == 1:
    compiled = _COMPILED_SECTION_1
    fallback = CsiClass.GENERAL_ITEM
  elif part_num == 2:
    compiled = _COMPILED_SECTION_2
    fallback = CsiClass.PRODUCT_SPEC
  elif part_num == 3:
    compiled = _COMPILED_SECTION_3
    fallback = CsiClass.EXECUTION_ITEM
  else:
    # Try parent section context with word-boundary matching to avoid
    # "PART 1" matching "PART 10".
    parent_lower = marker.parent_section.lower()
    if (
        "general" in parent_lower
        or re.search(r"\bpart\s+1\b", parent_lower)
    ):
      compiled = _COMPILED_SECTION_1
      fallback = CsiClass.GENERAL_ITEM
    elif (
        "product" in parent_lower
        or re.search(r"\bpart\s+2\b", parent_lower)
    ):
      compiled = _COMPILED_SECTION_2
      fallback = CsiClass.PRODUCT_SPEC
    elif (
        "execution" in parent_lower
        or re.search(r"\bpart\s+3\b", parent_lower)
    ):
      compiled = _COMPILED_SECTION_3
      fallback = CsiClass.EXECUTION_ITEM
    else:
      return CsiClass.UNCLASSIFIED

  # Check content first, then section heading. Content is more specific.
  for cls, pattern in compiled:
    if pattern.search(content):
      return cls
  for cls, pattern in compiled:
    if pattern.search(section):
      return cls

  return fallback


def _find_overlapping_markers(
    start: int,
    end: int,
    markers: list[StructuralMarker],
) -> list[StructuralMarker]:
  """Finds same-section leaf markers that overlap with the given span.

  Returns leaf-level markers (not part/section) whose extent overlaps
  the [start, end) range, constrained to markers sharing the same
  section context. This prevents cross-section unions.
  """
  candidates = []
  for m in markers:
    if m.marker_type in ("part", "section"):
      continue
    if m.pos < end and m.content_end > start:
      candidates.append(m)

  if not candidates:
    return []

  # Constrain to same-section siblings.
  # Use the section of the first overlapping marker as the reference.
  ref_section = candidates[0].section
  return [m for m in candidates if m.section == ref_section]


def _emit_extended(
    ext: data.Extraction,
    snap_start: int,
    snap_end: int,
    text: str,
    header_ranges: list[tuple[int, int]],
    seen_spans: set[tuple[int, int]],
    out: list[data.Extraction],
    marker: StructuralMarker | None = None,
) -> None:
  """Emits an extended extraction, deduplicating and clipping headers."""
  assert ext.char_interval is not None  # Caller guarantees this.
  assert ext.char_interval.start_pos is not None
  ext_start = ext.char_interval.start_pos
  ext_end = ext.char_interval.end_pos or ext_start

  # Enrich attributes with structural context when a marker is provided.
  attrs = ext.attributes
  if marker is not None:
    attrs = _build_structural_attributes(marker, ext.attributes)

  clipped = _clip_span(snap_start, snap_end, header_ranges)
  if clipped:
    # Use the sub-span that contains the original extraction.
    for c_start, c_end in clipped:
      if c_start >= c_end:
        continue  # Skip zero-length spans.
      if c_start <= ext_start and c_end >= ext_end:
        span_key = (c_start, c_end)
        if span_key in seen_spans:
          return  # Deduplicate: already emitted this span.
        seen_spans.add(span_key)
        new_ext = data.Extraction(
            extraction_class=ext.extraction_class,
            extraction_text=text[c_start:c_end].strip(),
            char_interval=data.CharInterval(
                start_pos=c_start, end_pos=c_end
            ),
            alignment_status=ext.alignment_status,
            extraction_index=ext.extraction_index,
            group_index=ext.group_index,
            description=ext.description,
            attributes=attrs,
        )
        out.append(new_ext)
        return
  # No clipped span fully contains the original; keep original.
  out.append(ext)


def snap_to_structure(
    doc: data.AnnotatedDocument,
    *,
    page_header_pattern: str | re.Pattern[str] | None = None,
    classifier: Callable[[StructuralMarker], str] | None = None,
    extend_spans: bool = True,
    gap_fill: bool = True,
    coverage_threshold: float = 0.3,
) -> data.AnnotatedDocument:
  """Snaps LLM extractions to structural item boundaries.

  Returns a new AnnotatedDocument with the same text but modified
  extractions:
  1. **Extend spans**: each LLM extraction is snapped to its enclosing
     structural item boundary.
  2. **Gap fill**: structural items with less than `coverage_threshold`
     LLM coverage get a new extraction using the `classifier`.

  Args:
    doc: The source AnnotatedDocument.
    page_header_pattern: Optional regex for page headers to skip.
    classifier: Callable mapping StructuralMarker to extraction class.
      Defaults to classify_csi_item.
    extend_spans: Whether to extend extraction spans to structural
      boundaries.
    gap_fill: Whether to create extractions for uncovered structural items.
    coverage_threshold: Minimum LLM coverage ratio for a structural item
      to be considered covered (0.0 to 1.0).

  Returns:
    A new AnnotatedDocument with adjusted extractions.

  Raises:
    ValueError: If coverage_threshold is not between 0.0 and 1.0.
  """
  if not 0.0 <= coverage_threshold <= 1.0:
    raise ValueError(
        f"coverage_threshold must be between 0.0 and 1.0, "
        f"got {coverage_threshold}"
    )

  if classifier is None:
    classifier = classify_csi_item

  text = doc.text or ""
  text_len = len(text)
  extractions = list(doc.extractions or [])

  if not text:
    return data.AnnotatedDocument(
        document_id=doc.document_id,
        text=text,
        extractions=list(extractions),
        source_metadata=doc.source_metadata,
    )

  markers = parse_structure(text, page_header_pattern)

  if not markers and not extend_spans and not gap_fill:
    return data.AnnotatedDocument(
        document_id=doc.document_id,
        text=text,
        extractions=list(extractions),
        source_metadata=doc.source_metadata,
    )

  # Pre-sort header ranges once for all _clip_span calls.
  header_ranges: list[tuple[int, int]] = []
  if page_header_pattern is not None:
    header_ranges = sorted(_find_header_ranges(text, page_header_pattern))

  new_extractions: list[data.Extraction] = []

  # Step 1: Extend spans.
  if extend_spans and markers:
    # Track which (start, end) spans we've already emitted to avoid
    # duplicates when multiple extractions snap to the same marker.
    seen_spans: set[tuple[int, int]] = set()

    for ext in extractions:
      if (
          ext.char_interval is None
          or ext.char_interval.start_pos is None
      ):
        new_extractions.append(ext)
        continue

      ext_start = max(0, ext.char_interval.start_pos)
      ext_end = min(
          ext.char_interval.end_pos or ext_start, text_len
      )

      # Find the tightest enclosing marker.
      best_marker = None
      for m in markers:
        if m.pos <= ext_start and m.content_end >= ext_end:
          if best_marker is None or (
              m.pos >= best_marker.pos
              and m.content_end <= best_marker.content_end
          ):
            best_marker = m

      if best_marker is not None and best_marker.marker_type not in (
          "part",
          "section",
      ):
        _emit_extended(
            ext, best_marker.pos, best_marker.content_end,
            text, header_ranges, seen_spans, new_extractions,
            marker=best_marker,
        )
      else:
        # No single enclosing leaf marker — try union of overlapping
        # leaf markers (for extractions that cross marker boundaries).
        overlapping = _find_overlapping_markers(
            ext_start, ext_end, markers
        )
        if overlapping:
          union_start = min(m.pos for m in overlapping)
          union_end = max(m.content_end for m in overlapping)
          _emit_extended(
              ext, union_start, union_end,
              text, header_ranges, seen_spans, new_extractions,
              marker=overlapping[0],
          )
        else:
          new_extractions.append(ext)
  else:
    new_extractions = list(extractions)

  # Rebuild coverage bitmap with extended extractions.
  if gap_fill and markers:
    extended_coverage = bytearray(text_len)
    for ext in new_extractions:
      if ext.char_interval and ext.char_interval.start_pos is not None:
        s = max(0, ext.char_interval.start_pos)
        e = min(ext.char_interval.end_pos or s, text_len)
        extended_coverage[s:e] = b"\x01" * (e - s)

    # Step 2: Gap-fill.
    for m in markers:
      if m.marker_type in ("part", "section"):
        continue

      # Calculate coverage of this marker's extent.
      item_len = m.content_end - m.pos
      if item_len <= 0:
        continue

      covered = sum(extended_coverage[m.pos : m.content_end])
      ratio = covered / item_len

      if ratio < coverage_threshold:
        # Skip boilerplate content.
        if _BOILERPLATE_PATTERN.match(m.content):
          continue
        # Clip around headers.
        clipped = _clip_span(m.pos, m.content_end, header_ranges)
        for c_start, c_end in clipped:
          item_text = text[c_start:c_end].strip()
          if not item_text:
            continue
          cls = classifier(m)
          new_extractions.append(data.Extraction(
              extraction_class=cls,
              extraction_text=item_text,
              char_interval=data.CharInterval(
                  start_pos=c_start, end_pos=c_end
              ),
              attributes=_build_structural_attributes(m),
          ))

  # Sort by position for consistent output.
  new_extractions.sort(
      key=lambda e: (
          e.char_interval.start_pos
          if e.char_interval and e.char_interval.start_pos is not None
          else float("inf")
      )
  )

  return data.AnnotatedDocument(
      document_id=doc.document_id,
      text=text,
      extractions=new_extractions,
      source_metadata=doc.source_metadata,
  )
