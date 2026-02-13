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

"""Utility functions for visualizing LangExtract extractions in notebooks.

Example
-------
>>> import langextract as lx
>>> doc = lx.extract(...)
>>> lx.visualize(doc)
"""

from __future__ import annotations

import dataclasses
import enum
import html
import itertools
import json
import pathlib
import secrets
import textwrap

import warnings

from langextract import io
from langextract.core import data

# Fallback if IPython is not present
try:
  from IPython import get_ipython  # type: ignore[import-not-found]
  from IPython.display import HTML  # type: ignore[import-not-found]
except ImportError:

  def get_ipython():  # type: ignore[no-redef]
    return None

  HTML = None  # pytype: disable=annotation-type-mismatch


def _is_jupyter() -> bool:
  """Check if we're in a Jupyter/IPython environment that can display HTML."""
  try:
    if get_ipython is None:
      return False
    ip = get_ipython()
    if ip is None:
      return False
    # Simple check: if we're in IPython and NOT in a plain terminal
    return ip.__class__.__name__ != 'TerminalInteractiveShell'
  except Exception:
    return False


def _make_instance_id() -> str:
  """Return a short random ID for scoping element IDs."""
  return secrets.token_hex(4)


_PALETTE: list[str] = [
    '#D2E3FC',  # Light Blue (Primary Container)
    '#C8E6C9',  # Light Green (Tertiary Container)
    '#FEF0C3',  # Light Yellow (Primary Color)
    '#F9DEDC',  # Light Red (Error Container)
    '#FFDDBE',  # Light Orange (Tertiary Container)
    '#EADDFF',  # Light Purple (Secondary/Tertiary Container)
    '#C4E9E4',  # Light Teal (Teal Container)
    '#FCE4EC',  # Light Pink (Pink Container)
    '#E8EAED',  # Very Light Grey (Neutral Highlight)
    '#DDE8E8',  # Pale Cyan (Cyan Container)
]

_VISUALIZATION_CSS = textwrap.dedent("""\
    <style>
    .lx-highlight { position: relative; border-radius:3px; padding:1px 2px;}
    .lx-highlight .lx-tooltip {
      visibility: hidden;
      opacity: 0;
      transition: opacity 0.2s ease-in-out;
      background: #333;
      color: #fff;
      text-align: left;
      border-radius: 4px;
      padding: 6px 8px;
      position: absolute;
      z-index: 1000;
      bottom: 125%;
      left: 50%;
      transform: translateX(-50%);
      font-size: 12px;
      max-width: 240px;
      white-space: normal;
      box-shadow: 0 2px 6px rgba(0,0,0,0.3);
    }
    .lx-highlight:hover .lx-tooltip { visibility: visible; opacity:1; }
    .lx-animated-wrapper { max-width: 100%; font-family: Arial, sans-serif; }
    .lx-controls {
      background: #fafafa; border: 1px solid #90caf9; border-radius: 8px;
      padding: 12px; margin-bottom: 16px;
    }
    .lx-button-row {
      display: flex; justify-content: center; gap: 8px; margin-bottom: 12px;
    }
    .lx-control-btn {
      background: #4285f4; color: white; border: none; border-radius: 4px;
      padding: 8px 16px; cursor: pointer; font-size: 13px; font-weight: 500;
      transition: background-color 0.2s;
    }
    .lx-control-btn:hover { background: #3367d6; }
    .lx-progress-container {
      margin-bottom: 8px;
    }
    .lx-progress-slider {
      width: 100%; margin: 0; appearance: none; height: 6px;
      background: #ddd; border-radius: 3px; outline: none;
    }
    .lx-progress-slider::-webkit-slider-thumb {
      appearance: none; width: 18px; height: 18px; background: #4285f4;
      border-radius: 50%; cursor: pointer;
    }
    .lx-progress-slider::-moz-range-thumb {
      width: 18px; height: 18px; background: #4285f4; border-radius: 50%;
      cursor: pointer; border: none;
    }
    .lx-status-text {
      text-align: center; font-size: 12px; color: #666; margin-top: 4px;
    }
    .lx-text-window {
      font-family: monospace; white-space: pre-wrap; border: 1px solid #90caf9;
      padding: 12px; max-height: 260px; overflow-y: auto; margin-bottom: 12px;
      line-height: 1.6;
    }
    .lx-attributes-panel {
      background: #fafafa; border: 1px solid #90caf9; border-radius: 6px;
      padding: 8px 10px; margin-top: 8px; font-size: 13px;
    }
    .lx-current-highlight {
      border-bottom: 4px solid #ff4444;
      font-weight: bold;
      animation: lx-pulse 1s ease-in-out;
    }
    @keyframes lx-pulse {
      0% { text-decoration-color: #ff4444; }
      50% { text-decoration-color: #ff0000; }
      100% { text-decoration-color: #ff4444; }
    }
    .lx-legend {
      font-size: 12px; margin-bottom: 8px;
      padding-bottom: 8px; border-bottom: 1px solid #e0e0e0;
    }
    .lx-label {
      display: inline-block;
      padding: 2px 4px;
      border-radius: 3px;
      margin-right: 4px;
      color: #000;
    }
    .lx-attr-key {
      font-weight: 600;
      color: #1565c0;
      letter-spacing: 0.3px;
    }
    .lx-attr-value {
      font-weight: 400;
      opacity: 0.85;
      letter-spacing: 0.2px;
    }

    /* Add optimizations with larger fonts and better readability for GIFs */
    .lx-gif-optimized .lx-text-window { font-size: 16px; line-height: 1.8; }
    .lx-gif-optimized .lx-attributes-panel { font-size: 15px; }
    .lx-gif-optimized .lx-current-highlight { text-decoration-thickness: 4px; }
    </style>""")


_TREE_CSS = textwrap.dedent("""\
    <style>
    .lx-pdf-layout { display: flex; gap: 8px; }
    .lx-tree-panel {
      width: 240px; min-width: 180px; max-height: 600px; overflow-y: auto;
      border: 1px solid #90caf9; border-radius: 6px; padding: 6px;
      font-size: 13px; font-family: Arial, sans-serif;
    }
    .lx-tree-header {
      display: flex; justify-content: space-between; align-items: center;
      margin-bottom: 6px; padding-bottom: 4px; border-bottom: 1px solid #e0e0e0;
    }
    .lx-tree-collapse-btn {
      background: none; border: 1px solid #ccc; border-radius: 3px;
      padding: 2px 6px; font-size: 11px; cursor: pointer; color: #555;
    }
    .lx-tree-collapse-btn:hover { background: #eee; }
    .lx-tree-root, .lx-tree-children {
      list-style: none; padding-left: 0; margin: 0;
    }
    .lx-tree-children { padding-left: 16px; display: none; }
    .lx-tree-node { margin: 2px 0; }
    .lx-tree-toggle {
      cursor: pointer; display: flex; align-items: center; gap: 4px;
      padding: 2px 4px; border-radius: 3px;
    }
    .lx-tree-toggle:hover { background: #f0f4ff; }
    .lx-tree-arrow {
      font-size: 9px; transition: transform 0.15s; display: inline-block;
      width: 12px; text-align: center;
    }
    .lx-tree-label { white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
    .lx-tree-expanded > .lx-tree-children { display: block; }
    .lx-tree-expanded > .lx-tree-toggle > .lx-tree-arrow { transform: rotate(90deg); }
    .lx-tree-leaf > .lx-tree-toggle > .lx-tree-arrow { visibility: hidden; }
    .lx-tree-active > .lx-tree-toggle {
      background: #d2e3fc; font-weight: 600;
    }
    .lx-pdf-content-area { flex: 1; min-width: 0; }
    </style>""")


_PDF_VISUALIZATION_CSS = textwrap.dedent("""\
    <style>
    .lx-pdf-pages-container {
      max-height: 600px; overflow-y: auto; border: 1px solid #90caf9;
      margin-bottom: 12px;
    }
    .lx-pdf-page {
      position: relative; margin: 8px 0; border: 1px solid #e0e0e0;
    }
    .lx-pdf-page img { width: 100%; display: block; }
    .lx-pdf-highlight-rect {
      position: absolute; opacity: 0.35;
      border: 1px solid transparent; border-radius: 2px;
      cursor: pointer;
    }
    .lx-pdf-highlight-rect .lx-pdf-tooltip {
      visibility: hidden;
      opacity: 0;
      transition: opacity 0.2s ease-in-out;
      background: #333;
      color: #fff;
      text-align: left;
      border-radius: 4px;
      padding: 6px 8px;
      position: absolute;
      z-index: 1000;
      bottom: 110%;
      left: 50%;
      transform: translateX(-50%);
      font-size: 12px;
      max-width: 240px;
      white-space: normal;
      box-shadow: 0 2px 6px rgba(0,0,0,0.3);
      pointer-events: none;
    }
    .lx-pdf-highlight-rect:hover .lx-pdf-tooltip {
      visibility: visible; opacity: 1;
    }
    .lx-pdf-highlight-rect.lx-active {
      border: 3px solid #ff4444; opacity: 0.55;
      box-shadow: 0 0 8px rgba(255, 68, 68, 0.5);
      animation: lx-pdf-pulse 1.5s ease-in-out infinite;
    }
    @keyframes lx-pdf-pulse {
      0%, 100% { opacity: 0.55; }
      50% { opacity: 0.7; }
    }
    </style>""")


def _assign_colors(extractions: list[data.Extraction]) -> dict[str, str]:
  """Assigns a background colour to each extraction class.

  Args:
    extractions: list of extractions.

  Returns:
    Mapping from extraction_class to a hex colour string.
  """
  classes = {e.extraction_class for e in extractions if e.char_interval}
  color_map: dict[str, str] = {}
  palette_cycle = itertools.cycle(_PALETTE)
  for cls in sorted(classes):
    color_map[cls] = next(palette_cycle)
  return color_map


def _filter_valid_extractions(
    extractions: list[data.Extraction],
) -> list[data.Extraction]:
  """Filters extractions to only include those with valid char intervals."""
  return [
      e
      for e in extractions
      if (
          e.char_interval
          and e.char_interval.start_pos is not None
          and e.char_interval.end_pos is not None
      )
  ]


def _has_hierarchy_data(extractions: list[data.Extraction]) -> bool:
  """Returns True if any extraction has a ``section`` attribute."""
  return any(
      e.attributes and e.attributes.get('section')
      for e in extractions
  )


def _build_tree_data(
    extractions: list[data.Extraction],
    color_map: dict[str, str],
) -> list[dict]:
  """Builds a tree structure from section/parent_section attributes.

  Args:
    extractions: Extractions with valid char_intervals.
    color_map: Mapping of extraction_class to colour.

  Returns:
    List of root node dicts, each with keys:
      section, label, extractionIndex, color, children.
  """
  # Collect unique sections in order of first appearance.
  section_nodes: dict[str, dict] = {}
  for i, e in enumerate(extractions):
    if not e.attributes or not e.attributes.get('section'):
      continue
    section = str(e.attributes['section'])
    if section not in section_nodes:
      parent = str(e.attributes.get('parent_section', '')) or ''
      colour = color_map.get(e.extraction_class, '#ffff8d')
      section_nodes[section] = {
          'section': section,
          'label': section,
          'extractionIndex': i,
          'color': colour,
          'children': [],
          '_parent': parent,
      }

  # Build parent-child relationships.
  roots: list[dict] = []
  for node in section_nodes.values():
    parent_key = node.pop('_parent')
    if parent_key and parent_key in section_nodes:
      section_nodes[parent_key]['children'].append(node)
    else:
      roots.append(node)

  return roots


def _build_tree_html(tree_data: list[dict], iid: str) -> str:
  """Renders tree data as nested ``<ul>/<li>`` HTML.

  Args:
    tree_data: List of root node dicts from ``_build_tree_data``.
    iid: Instance ID for element scoping.

  Returns:
    HTML string, or empty string when *tree_data* is empty.
  """
  if not tree_data:
    return ''

  def _render_node(node: dict) -> str:
    has_children = bool(node.get('children'))
    leaf_cls = '' if has_children else ' lx-tree-leaf'
    children_html = ''
    if has_children:
      items = ''.join(_render_node(c) for c in node['children'])
      children_html = f'<ul class="lx-tree-children">{items}</ul>'

    label_esc = html.escape(node['label'])
    return (
        f'<li class="lx-tree-node{leaf_cls}"'
        f' data-tree-idx="{node["extractionIndex"]}"'
        f' data-tree-section="{html.escape(node["section"])}">'
        f'<span class="lx-tree-toggle">'
        f'<span class="lx-tree-arrow">&#9654;</span>'
        f'<span class="lx-tree-label"'
        f' style="border-left:3px solid {node["color"]};padding-left:4px;">'
        f'{label_esc}</span></span>'
        f'{children_html}</li>'
    )

  items = ''.join(_render_node(n) for n in tree_data)
  return (
      f'<div class="lx-tree-panel" id="{iid}_treePanel">'
      f'<div class="lx-tree-header">'
      f'<strong>Outline</strong>'
      f'<button class="lx-tree-collapse-btn" data-action="collapseAll">'
      f'Collapse All</button></div>'
      f'<ul class="lx-tree-root">{items}</ul></div>'
  )


class TagType(enum.Enum):
  """Enum for span boundary tag types."""

  START = 'start'
  END = 'end'


@dataclasses.dataclass(frozen=True)
class SpanPoint:
  """Represents a span boundary point for HTML generation.

  Attributes:
    position: Character position in the text.
    tag_type: Type of span boundary (START or END).
    span_idx: Index of the span for HTML data-idx attribute.
    extraction: The extraction data associated with this span.
  """

  position: int
  tag_type: TagType
  span_idx: int
  extraction: data.Extraction


def _build_highlighted_text(
    text: str,
    extractions: list[data.Extraction],
    color_map: dict[str, str],
) -> str:
  """Returns text with <span> highlights inserted, supporting nesting.

  Args:
    text: Original document text.
    extractions: List of extraction objects with char_intervals.
    color_map: Mapping of extraction_class to colour.
  """
  points = []
  span_lengths = {}
  for index, extraction in enumerate(extractions):
    if (
        not extraction.char_interval
        or extraction.char_interval.start_pos is None
        or extraction.char_interval.end_pos is None
        or extraction.char_interval.start_pos
        >= extraction.char_interval.end_pos
    ):
      continue

    start_pos = extraction.char_interval.start_pos
    end_pos = extraction.char_interval.end_pos
    points.append(SpanPoint(start_pos, TagType.START, index, extraction))
    points.append(SpanPoint(end_pos, TagType.END, index, extraction))
    span_lengths[index] = end_pos - start_pos

  def sort_key(point: SpanPoint):
    """Sorts span boundary points for proper HTML nesting.

    Sorts by position first, then handles ties at the same position to ensure
    proper HTML nesting. At the same position:
    1. End tags come before start tags (to close before opening)
    2. Among end tags: shorter spans close first
    3. Among start tags: longer spans open first

    Args:
      point: SpanPoint containing position, tag_type, span_idx, and extraction.

    Returns:
      Sort key tuple ensuring proper nesting order.
    """
    span_length = span_lengths.get(point.span_idx, 0)

    if point.tag_type == TagType.END:
      return (point.position, 0, span_length)
    else:  # point.tag_type == TagType.START
      return (point.position, 1, -span_length)

  points.sort(key=sort_key)

  html_parts: list[str] = []
  cursor = 0
  for point in points:
    if point.position > cursor:
      html_parts.append(html.escape(text[cursor : point.position]))

    if point.tag_type == TagType.START:
      colour = color_map.get(point.extraction.extraction_class, '#ffff8d')
      highlight_class = ' lx-current-highlight' if point.span_idx == 0 else ''

      span_html = (
          f'<span class="lx-highlight{highlight_class}"'
          f' data-idx="{point.span_idx}" style="background-color:{colour};">'
      )
      html_parts.append(span_html)
    else:  # point.tag_type == TagType.END
      html_parts.append('</span>')

    cursor = point.position

  if cursor < len(text):
    html_parts.append(html.escape(text[cursor:]))
  return ''.join(html_parts)


def _build_legend_html(color_map: dict[str, str]) -> str:
  """Builds legend HTML showing extraction classes and their colors."""
  if not color_map:
    return ''

  legend_items = []
  for extraction_class, colour in color_map.items():
    legend_items.append(
        '<span class="lx-label"'
        f' style="background-color:{colour};">{html.escape(extraction_class)}</span>'
    )
  return (
      '<div class="lx-legend">Highlights Legend:'
      f' {" ".join(legend_items)}</div>'
  )


def _format_attributes(attributes: dict | None) -> str:
  """Formats attributes as a single-line string."""
  if not attributes:
    return '{}'

  valid_attrs = {
      key: value
      for key, value in attributes.items()
      if value not in (None, '', 'null')
  }

  if not valid_attrs:
    return '{}'

  attrs_parts = []
  for key, value in valid_attrs.items():
    # Clean up array formatting for better readability
    if isinstance(value, list):
      value_str = ', '.join(str(v) for v in value)
    else:
      value_str = str(value)
    attrs_parts.append(
        f'<span class="lx-attr-key">{html.escape(str(key))}</span>: <span'
        f' class="lx-attr-value">{html.escape(value_str)}</span>'
    )
  return '{' + ', '.join(attrs_parts) + '}'


def _prepare_extraction_data(
    text: str,
    extractions: list[data.Extraction],
    color_map: dict[str, str],
    context_chars: int = 150,
) -> list[dict]:
  """Prepares JavaScript data for extractions."""
  extraction_data = []
  for i, extraction in enumerate(extractions):
    # Assertions to inform pytype about the invariants guaranteed by _filter_valid_extractions
    assert (
        extraction.char_interval is not None
    ), 'char_interval must be non-None for valid extractions'
    assert (
        extraction.char_interval.start_pos is not None
    ), 'start_pos must be non-None for valid extractions'
    assert (
        extraction.char_interval.end_pos is not None
    ), 'end_pos must be non-None for valid extractions'

    start_pos = extraction.char_interval.start_pos
    end_pos = extraction.char_interval.end_pos

    context_start = max(0, start_pos - context_chars)
    context_end = min(len(text), end_pos + context_chars)

    before_text = text[context_start:start_pos]
    extraction_text = text[start_pos:end_pos]
    after_text = text[end_pos:context_end]

    colour = color_map.get(extraction.extraction_class, '#ffff8d')

    # Build attributes display
    attributes_html = (
        '<div><strong>class:</strong>'
        f' {html.escape(extraction.extraction_class)}</div>'
    )
    attributes_html += (
        '<div><strong>attributes:</strong>'
        f' {_format_attributes(extraction.attributes)}</div>'
    )

    section = ''
    if extraction.attributes and extraction.attributes.get('section'):
      section = str(extraction.attributes['section'])

    extraction_data.append({
        'index': i,
        'class': extraction.extraction_class,
        'text': extraction.extraction_text,
        'color': colour,
        'startPos': start_pos,
        'endPos': end_pos,
        'beforeText': html.escape(before_text),
        'extractionText': html.escape(extraction_text),
        'afterText': html.escape(after_text),
        'attributesHtml': attributes_html,
        'section': section,
    })

  return extraction_data


def _build_visualization_html(
    text: str,
    extractions: list[data.Extraction],
    color_map: dict[str, str],
    animation_speed: float = 1.0,
    show_legend: bool = True,
    _instance_id: str | None = None,
) -> str:
  """Builds the complete visualization HTML."""
  if not extractions:
    return (
        '<div class="lx-animated-wrapper"><p>No extractions to'
        ' animate.</p></div>'
    )

  iid = _instance_id or _make_instance_id()

  # Sort extractions by position for proper HTML nesting.
  def _extraction_sort_key(extraction):
    """Sort by position, then by span length descending for proper nesting."""
    start = extraction.char_interval.start_pos
    end = extraction.char_interval.end_pos
    span_length = end - start
    return (start, -span_length)  # longer spans first

  sorted_extractions = sorted(extractions, key=_extraction_sort_key)

  highlighted_text = _build_highlighted_text(
      text, sorted_extractions, color_map
  )
  extraction_data = _prepare_extraction_data(
      text, sorted_extractions, color_map
  )
  legend_html = _build_legend_html(color_map) if show_legend else ''

  js_data = json.dumps(extraction_data)

  # Prepare pos_info_str safely for pytype for the f-string below
  first_extraction = extractions[0]
  assert (
      first_extraction.char_interval
      and first_extraction.char_interval.start_pos is not None
      and first_extraction.char_interval.end_pos is not None
  ), 'first extraction must have valid char_interval with start_pos and end_pos'
  pos_info_str = f'[{first_extraction.char_interval.start_pos}-{first_extraction.char_interval.end_pos}]'

  html_content = textwrap.dedent(f"""
    <div id="{iid}_wrapper" class="lx-animated-wrapper">
      <div class="lx-attributes-panel">
        {legend_html}
        <div id="{iid}_attributesContainer"></div>
      </div>
      <div class="lx-text-window" id="{iid}_textWindow">
        {highlighted_text}
      </div>
      <div class="lx-controls">
        <div class="lx-button-row">
          <button class="lx-control-btn" data-action="playPause">&#9654;&#65039; Play</button>
          <button class="lx-control-btn" data-action="prev">&#9198; Previous</button>
          <button class="lx-control-btn" data-action="next">&#9197; Next</button>
        </div>
        <div class="lx-progress-container">
          <input type="range" id="{iid}_progressSlider" class="lx-progress-slider"
                 min="0" max="{len(extractions)-1}" value="0">
        </div>
        <div class="lx-status-text">
          Entity <span id="{iid}_entityInfo">1/{len(extractions)}</span> |
          Pos <span id="{iid}_posInfo">{pos_info_str}</span>
        </div>
      </div>
    </div>

    <script>
      (function() {{
        var container = document.getElementById('{iid}_wrapper');
        var extractions = {js_data};
        var currentIndex = 0;
        var isPlaying = false;
        var animationInterval = null;
        var animationSpeed = {animation_speed};

        function updateDisplay() {{
          var extraction = extractions[currentIndex];
          if (!extraction) return;

          container.querySelector('#{iid}_attributesContainer').innerHTML = extraction.attributesHtml;
          container.querySelector('#{iid}_entityInfo').textContent = (currentIndex + 1) + '/' + extractions.length;
          container.querySelector('#{iid}_posInfo').textContent = '[' + extraction.startPos + '-' + extraction.endPos + ']';
          container.querySelector('#{iid}_progressSlider').value = currentIndex;

          var playBtn = container.querySelector('[data-action="playPause"]');
          if (playBtn) playBtn.textContent = isPlaying ? '\\u23F8 Pause' : '\\u25B6\\uFE0F Play';

          var prevHighlight = container.querySelector('.lx-text-window .lx-current-highlight');
          if (prevHighlight) prevHighlight.classList.remove('lx-current-highlight');
          var currentSpan = container.querySelector('.lx-text-window span[data-idx="' + currentIndex + '"]');
          if (currentSpan) {{
            currentSpan.classList.add('lx-current-highlight');
            currentSpan.scrollIntoView({{block: 'center', behavior: 'smooth'}});
          }}
        }}

        function nextExtraction() {{
          currentIndex = (currentIndex + 1) % extractions.length;
          updateDisplay();
        }}

        function prevExtraction() {{
          currentIndex = (currentIndex - 1 + extractions.length) % extractions.length;
          updateDisplay();
        }}

        function jumpToExtraction(index) {{
          currentIndex = parseInt(index);
          updateDisplay();
        }}

        function playPause() {{
          if (isPlaying) {{
            clearInterval(animationInterval);
            isPlaying = false;
          }} else {{
            animationInterval = setInterval(nextExtraction, animationSpeed * 1000);
            isPlaying = true;
          }}
          updateDisplay();
        }}

        container.querySelector('[data-action="playPause"]').addEventListener('click', playPause);
        container.querySelector('[data-action="prev"]').addEventListener('click', prevExtraction);
        container.querySelector('[data-action="next"]').addEventListener('click', nextExtraction);
        container.querySelector('#{iid}_progressSlider').addEventListener('change', function() {{
          jumpToExtraction(this.value);
        }});

        document.addEventListener('keydown', function(e) {{
          var rect = container.getBoundingClientRect();
          if (rect.bottom < 0 || rect.top > window.innerHeight) return;
          if (e.key === 'ArrowRight' || e.key === 'ArrowDown') {{
            e.preventDefault(); nextExtraction();
          }} else if (e.key === 'ArrowLeft' || e.key === 'ArrowUp') {{
            e.preventDefault(); prevExtraction();
          }} else if (e.key === ' ') {{
            e.preventDefault(); playPause();
          }}
        }});

        updateDisplay();
      }})();
    </script>""")

  return html_content


def _build_pdf_visualization_html(
    pdf_context,
    extractions: list[data.Extraction],
    color_map: dict[str, str],
    text: str,
    animation_speed: float = 1.0,
    show_legend: bool = True,
    pdf_dpi: int = 150,
    _instance_id: str | None = None,
) -> str:
  """Builds HTML visualization with PDF page images and highlight overlays."""
  from langextract import pdf as pdf_module  # pylint: disable=import-outside-toplevel

  iid = _instance_id or _make_instance_id()

  # Sort extractions by position.
  def _extraction_sort_key(extraction):
    start = extraction.char_interval.start_pos
    end = extraction.char_interval.end_pos
    return (start, -(end - start))

  sorted_extractions = sorted(extractions, key=_extraction_sort_key)

  # Build highlight rects for each extraction.
  all_rects: list[dict] = []  # Each has extra 'idx', 'color', 'class', 'text' keys.
  pages_with_highlights: set[int] = set()

  for i, extraction in enumerate(sorted_extractions):
    assert extraction.char_interval is not None
    assert extraction.char_interval.start_pos is not None
    assert extraction.char_interval.end_pos is not None

    bboxes = pdf_module.map_interval_to_bboxes(
        extraction.char_interval.start_pos,
        extraction.char_interval.end_pos,
        pdf_context.char_bboxes,
    )
    line_rects = pdf_module.merge_to_line_rects(bboxes)
    colour = color_map.get(extraction.extraction_class, '#ffff8d')

    for rect in line_rects:
      rect['idx'] = i
      rect['color'] = colour
      rect['extraction_class'] = extraction.extraction_class
      rect['extraction_text'] = extraction.extraction_text or ''
      pages_with_highlights.add(rect['page_index'])
      all_rects.append(rect)

  # Render only pages that have highlights (or all if none found).
  if pages_with_highlights:
    page_indices = sorted(pages_with_highlights)
  else:
    page_indices = list(range(len(pdf_context.pages)))

  rendered_pages = pdf_module.render_pdf_pages(
      pdf_context.pdf_path, dpi=pdf_dpi, page_indices=page_indices
  )

  # Build page info lookup for percentage conversion.
  page_info_map = {p.index: p for p in pdf_context.pages}

  # Build HTML for each page with overlay divs.
  pages_html_parts: list[str] = []
  for page_idx, b64_img, mime_type in rendered_pages:
    pinfo = page_info_map[page_idx]
    page_rects = [r for r in all_rects if r['page_index'] == page_idx]

    rects_html = []
    for r in page_rects:
      left_pct = (r['x0'] / pinfo.width) * 100
      top_pct = (r['y0'] / pinfo.height) * 100
      width_pct = ((r['x1'] - r['x0']) / pinfo.width) * 100
      height_pct = ((r['y1'] - r['y0']) / pinfo.height) * 100
      active_cls = ' lx-active' if r['idx'] == 0 else ''

      tooltip_text = html.escape(
          f"{r['extraction_class']}: {r['extraction_text'][:60]}"
      )
      rects_html.append(
          f'<div class="lx-pdf-highlight-rect{active_cls}"'
          f' data-idx="{r["idx"]}" data-page="{page_idx}"'
          f' style="left:{left_pct:.4f}%;top:{top_pct:.4f}%;'
          f'width:{width_pct:.4f}%;height:{height_pct:.4f}%;'
          f'background-color:{r["color"]};">'
          f'<span class="lx-pdf-tooltip">{tooltip_text}</span>'
          f'</div>'
      )

    pages_html_parts.append(
        f'<div class="lx-pdf-page" data-page="{page_idx}">'
        f'<img src="data:{mime_type};base64,{b64_img}" alt="Page {page_idx + 1}">'
        f'{"".join(rects_html)}</div>'
    )

  extraction_data = _prepare_extraction_data(
      text, sorted_extractions, color_map
  )
  legend_html = _build_legend_html(color_map) if show_legend else ''
  js_data = json.dumps(extraction_data)

  first = sorted_extractions[0]
  assert (
      first.char_interval
      and first.char_interval.start_pos is not None
      and first.char_interval.end_pos is not None
  )
  pos_info_str = (
      f'[{first.char_interval.start_pos}-{first.char_interval.end_pos}]'
  )

  # Build optional hierarchy tree.
  has_tree = _has_hierarchy_data(sorted_extractions)
  tree_html = ''
  if has_tree:
    tree_data = _build_tree_data(sorted_extractions, color_map)
    tree_html = _build_tree_html(tree_data, iid)

  # Wrap PDF pages with tree layout when hierarchy is present.
  pages_joined = ''.join(pages_html_parts)
  if has_tree:
    pdf_body = (
        f'<div class="lx-pdf-layout">'
        f'{tree_html}'
        f'<div class="lx-pdf-content-area">'
        f'<div class="lx-pdf-pages-container" id="{iid}_pdfPagesContainer">'
        f'{pages_joined}</div></div></div>'
    )
  else:
    pdf_body = (
        f'<div class="lx-pdf-pages-container" id="{iid}_pdfPagesContainer">'
        f'{pages_joined}</div>'
    )

  # Tree JS helpers (only emitted when tree is present).
  tree_js = ''
  if has_tree:
    tree_js = textwrap.dedent(f"""\

        // --- Tree panel logic ---
        function updateTreeHighlight() {{
          var section = extractions[currentIndex] ? extractions[currentIndex].section : '';
          container.querySelectorAll('.lx-tree-node.lx-tree-active').forEach(
            function(el) {{ el.classList.remove('lx-tree-active'); }}
          );
          if (!section) return;
          var node = container.querySelector('.lx-tree-node[data-tree-section="' + section + '"]');
          if (node) {{
            node.classList.add('lx-tree-active');
            // Auto-expand ancestors.
            var parent = node.parentElement;
            while (parent) {{
              if (parent.classList && parent.classList.contains('lx-tree-node')) {{
                parent.classList.add('lx-tree-expanded');
              }}
              parent = parent.parentElement;
            }}
          }}
        }}

        // Toggle expand/collapse on tree nodes.
        container.querySelectorAll('.lx-tree-toggle').forEach(function(toggle) {{
          toggle.addEventListener('click', function() {{
            var li = toggle.closest('.lx-tree-node');
            if (!li) return;
            li.classList.toggle('lx-tree-expanded');
            var idx = li.getAttribute('data-tree-idx');
            if (idx !== null) {{
              jumpToExtraction(idx);
            }}
          }});
        }});

        // Collapse All / Expand All button.
        var collapseBtn = container.querySelector('[data-action="collapseAll"]');
        if (collapseBtn) {{
          var allExpanded = false;
          collapseBtn.addEventListener('click', function() {{
            var nodes = container.querySelectorAll('.lx-tree-node');
            if (allExpanded) {{
              nodes.forEach(function(n) {{ n.classList.remove('lx-tree-expanded'); }});
              collapseBtn.textContent = 'Expand All';
              allExpanded = false;
            }} else {{
              nodes.forEach(function(n) {{
                if (n.querySelector('.lx-tree-children')) {{
                  n.classList.add('lx-tree-expanded');
                }}
              }});
              collapseBtn.textContent = 'Collapse All';
              allExpanded = true;
            }}
          }});
        }}
    """)

  # Call updateTreeHighlight inside updateDisplay when tree is present.
  tree_update_call = (
      '\n          updateTreeHighlight();' if has_tree else ''
  )

  html_content = textwrap.dedent(f"""
    <div id="{iid}_wrapper" class="lx-animated-wrapper">
      <div class="lx-attributes-panel">
        {legend_html}
        <div id="{iid}_attributesContainer"></div>
      </div>
      {pdf_body}
      <div class="lx-controls">
        <div class="lx-button-row">
          <button class="lx-control-btn" data-action="playPause">&#9654;&#65039; Play</button>
          <button class="lx-control-btn" data-action="prev">&#9198; Previous</button>
          <button class="lx-control-btn" data-action="next">&#9197; Next</button>
        </div>
        <div class="lx-progress-container">
          <input type="range" id="{iid}_progressSlider" class="lx-progress-slider"
                 min="0" max="{len(sorted_extractions)-1}" value="0">
        </div>
        <div class="lx-status-text">
          Entity <span id="{iid}_entityInfo">1/{len(sorted_extractions)}</span> |
          Pos <span id="{iid}_posInfo">{pos_info_str}</span>
        </div>
      </div>
    </div>

    <script>
      (function() {{
        var container = document.getElementById('{iid}_wrapper');
        var extractions = {js_data};
        var currentIndex = 0;
        var isPlaying = false;
        var animationInterval = null;
        var animationSpeed = {animation_speed};

        function updateDisplay() {{
          var extraction = extractions[currentIndex];
          if (!extraction) return;

          container.querySelector('#{iid}_attributesContainer').innerHTML = extraction.attributesHtml;
          container.querySelector('#{iid}_entityInfo').textContent = (currentIndex + 1) + '/' + extractions.length;
          container.querySelector('#{iid}_posInfo').textContent = '[' + extraction.startPos + '-' + extraction.endPos + ']';
          container.querySelector('#{iid}_progressSlider').value = currentIndex;

          var playBtn = container.querySelector('[data-action="playPause"]');
          if (playBtn) playBtn.textContent = isPlaying ? '\\u23F8 Pause' : '\\u25B6\\uFE0F Play';

          // Remove active from all highlight rects.
          container.querySelectorAll('.lx-pdf-highlight-rect.lx-active').forEach(
            function(el) {{ el.classList.remove('lx-active'); }}
          );
          // Add active to current extraction's rects.
          container.querySelectorAll('.lx-pdf-highlight-rect[data-idx="' + currentIndex + '"]').forEach(
            function(el) {{ el.classList.add('lx-active'); }}
          );
          // Scroll the first active rect into view.
          var firstActive = container.querySelector('.lx-pdf-highlight-rect.lx-active');
          if (firstActive) {{
            firstActive.scrollIntoView({{block: 'center', behavior: 'smooth'}});
          }}{tree_update_call}
        }}

        function nextExtraction() {{
          currentIndex = (currentIndex + 1) % extractions.length;
          updateDisplay();
        }}

        function prevExtraction() {{
          currentIndex = (currentIndex - 1 + extractions.length) % extractions.length;
          updateDisplay();
        }}

        function jumpToExtraction(index) {{
          currentIndex = parseInt(index);
          updateDisplay();
        }}

        function playPause() {{
          if (isPlaying) {{
            clearInterval(animationInterval);
            isPlaying = false;
          }} else {{
            animationInterval = setInterval(nextExtraction, animationSpeed * 1000);
            isPlaying = true;
          }}
          updateDisplay();
        }}

        container.querySelector('[data-action="playPause"]').addEventListener('click', playPause);
        container.querySelector('[data-action="prev"]').addEventListener('click', prevExtraction);
        container.querySelector('[data-action="next"]').addEventListener('click', nextExtraction);
        container.querySelector('#{iid}_progressSlider').addEventListener('change', function() {{
          jumpToExtraction(this.value);
        }});

        // Click-to-navigate on highlight rects.
        container.querySelectorAll('.lx-pdf-highlight-rect').forEach(function(el) {{
          el.addEventListener('click', function() {{
            jumpToExtraction(el.getAttribute('data-idx'));
          }});
        }});

        document.addEventListener('keydown', function(e) {{
          var rect = container.getBoundingClientRect();
          if (rect.bottom < 0 || rect.top > window.innerHeight) return;
          if (e.key === 'ArrowRight' || e.key === 'ArrowDown') {{
            e.preventDefault(); nextExtraction();
          }} else if (e.key === 'ArrowLeft' || e.key === 'ArrowUp') {{
            e.preventDefault(); prevExtraction();
          }} else if (e.key === ' ') {{
            e.preventDefault(); playPause();
          }}
        }});
        {tree_js}
        updateDisplay();
      }})();
    </script>""")

  return html_content


def visualize(
    data_source: data.AnnotatedDocument | str | pathlib.Path,
    *,
    animation_speed: float = 1.0,
    show_legend: bool = True,
    gif_optimized: bool = True,
    pdf_path: str | pathlib.Path | None = None,
    pdf_dpi: int = 150,
    _instance_id: str | None = None,
) -> HTML | str:
  """Visualises extraction data as animated highlighted HTML.

  When a PDF source is available (either via *pdf_path* or stored in the
  document's ``source_metadata``), the visualisation renders actual PDF
  page images with coloured bounding-box overlays.  Otherwise it falls
  back to the default span-highlighted plain text mode.

  Args:
    data_source: Either an AnnotatedDocument or path to a JSONL file.
    animation_speed: Animation speed in seconds between extractions.
    show_legend: If ``True``, appends a colour legend mapping extraction classes
      to colours.
    gif_optimized: If ``True``, applies GIF-optimized styling with larger fonts,
      better contrast, and improved dimensions for video capture.
    pdf_path: Explicit path to the source PDF. When ``None`` the path is
      read from ``source_metadata`` if available.
    pdf_dpi: Resolution for rendering PDF pages (default 150).
    _instance_id: Override the random instance ID (for test determinism).

  Returns:
    An :class:`IPython.display.HTML` object if IPython is available, otherwise
    the generated HTML string.
  """
  # Load document if it's a file path
  if isinstance(data_source, (str, pathlib.Path)):
    file_path = pathlib.Path(data_source)
    if not file_path.exists():
      raise FileNotFoundError(f'JSONL file not found: {file_path}')

    documents = list(io.load_annotated_documents_jsonl(file_path))
    if not documents:
      raise ValueError(f'No documents found in JSONL file: {file_path}')

    annotated_doc = documents[0]  # Use first document
  else:
    annotated_doc = data_source

  if not annotated_doc or annotated_doc.text is None:
    raise ValueError('annotated_doc must contain text to visualise.')

  if annotated_doc.extractions is None:
    raise ValueError('annotated_doc must contain extractions to visualise.')

  # Resolve PDF path: explicit param > source_metadata > None
  resolved_pdf_path: str | None = None
  if pdf_path is not None:
    resolved_pdf_path = str(pdf_path)
  elif (
      annotated_doc.source_metadata
      and annotated_doc.source_metadata.get("source_type") == "pdf"
  ):
    resolved_pdf_path = annotated_doc.source_metadata.get("pdf_path")

  # If we have a PDF path, verify it still exists.
  if resolved_pdf_path and not pathlib.Path(resolved_pdf_path).is_file():
    warnings.warn(
        f"PDF file not found at {resolved_pdf_path!r}; "
        "falling back to text-based visualisation.",
        UserWarning,
        stacklevel=2,
    )
    resolved_pdf_path = None

  # Filter valid extractions - show ALL of them
  valid_extractions = _filter_valid_extractions(annotated_doc.extractions)

  if not valid_extractions:
    empty_html = (
        '<div class="lx-animated-wrapper"><p>No valid extractions to'
        ' animate.</p></div>'
    )
    full_html = _VISUALIZATION_CSS + empty_html
    if HTML is not None and _is_jupyter():
      return HTML(full_html)
    return full_html

  color_map = _assign_colors(valid_extractions)

  # PDF mode: render page images with overlay highlight rectangles.
  if resolved_pdf_path:
    from langextract import pdf as pdf_module  # pylint: disable=import-outside-toplevel

    pdf_context = pdf_module.load_pdf(resolved_pdf_path)

    visualization_html = _build_pdf_visualization_html(
        pdf_context,
        valid_extractions,
        color_map,
        annotated_doc.text,
        animation_speed,
        show_legend,
        pdf_dpi,
        _instance_id=_instance_id,
    )
    tree_css = _TREE_CSS if _has_hierarchy_data(valid_extractions) else ''
    full_html = (
        _VISUALIZATION_CSS + _PDF_VISUALIZATION_CSS + tree_css
        + visualization_html
    )
  else:
    visualization_html = _build_visualization_html(
        annotated_doc.text,
        valid_extractions,
        color_map,
        animation_speed,
        show_legend,
        _instance_id=_instance_id,
    )
    full_html = _VISUALIZATION_CSS + visualization_html

  # Apply GIF optimizations if requested
  if gif_optimized:
    full_html = full_html.replace(
        'class="lx-animated-wrapper"',
        'class="lx-animated-wrapper lx-gif-optimized"',
    )

  if HTML is not None and _is_jupyter():
    return HTML(full_html)
  return full_html
