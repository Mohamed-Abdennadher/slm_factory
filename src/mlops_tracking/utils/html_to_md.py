"""
html_to_md.py — Convert Surya V2 HTML output to clean markdown text.

Surya V2 only produces HTML. For the "raw text" benchmark scenario we need
plain markdown so it's comparable with the other engines (Docling, Marker, etc.).

Table/complex-layout scenarios keep their HTML as-is — this module is only
called for the raw_text normalisation step.
"""

from __future__ import annotations

import re
from html.parser import HTMLParser
from typing import List


class _SuryaHTMLToMarkdown(HTMLParser):
    """State-machine parser that walks Surya's div-block HTML and emits
    markdown text, respecting semantic labels embedded in data-label attrs.

    Surya HTML structure
    --------------------
    <div class="page" data-page="N">
      <div class="page-header">Page N</div>
      <div data-bbox="..." data-label="SectionHeader"><b>Title</b></div>
      <div data-bbox="..." data-label="Text"><p>paragraph …</p></div>
      <div data-bbox="..." data-label="ListGroup"><ul>…</ul></div>
      <div data-bbox="..." data-label="PageHeader">…</div>
      <div data-bbox="..." data-label="PageFooter">…</div>
      <div data-bbox="..." data-label="TableOfContents"><table>…</table></div>
    </div>
    """

    # Labels we skip entirely (not part of body text)
    _SKIP_LABELS = {"PageHeader", "PageFooter"}

    def __init__(self) -> None:
        super().__init__()
        self._parts: List[str] = []
        self._current_label: str | None = None
        self._skip_block: bool = False
        self._inline_tag_stack: List[str] = []
        self._in_heading: bool = False
        self._heading_level: int = 0
        self._in_list_item: bool = False
        self._list_depth: int = 0
        self._in_table: bool = False
        self._in_td: bool = False
        self._table_rows: List[List[str]] = []
        self._current_row: List[str] = []
        self._cell_text: List[str] = []
        self._page_break_pending: bool = False

    # ── helpers ──────────────────────────────────────────────────────

    def _flush(self, text: str) -> None:
        if not self._skip_block:
            self._parts.append(text)

    # ── parser callbacks ─────────────────────────────────────────────

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_dict = dict(attrs)

        # ── page divs ──
        if tag == "div":
            cls = attr_dict.get("class", "")
            label = attr_dict.get("data-label", "")

            if "page-header" in cls:
                # "Page N" visual header — skip it
                self._skip_block = True
                return

            if cls == "page" or "page" in cls.split():
                # Page boundary
                if self._page_break_pending:
                    self._flush("\n\n---\n\n")
                self._page_break_pending = True
                return

            if label:
                self._current_label = label
                if label in self._SKIP_LABELS:
                    self._skip_block = True
                return

        if self._skip_block:
            return

        # ── inline formatting ──
        if tag == "b" or tag == "strong":
            self._flush("**")
            self._inline_tag_stack.append(tag)
        elif tag == "i" or tag == "em":
            self._flush("*")
            self._inline_tag_stack.append(tag)
        elif tag == "u":
            # Markdown has no underline; use emphasis as fallback
            self._flush("*")
            self._inline_tag_stack.append(tag)
        elif tag == "br" or tag == "br/":
            self._flush("\n")

        # ── headings ──
        elif tag in ("h1", "h2", "h3", "h4", "h5", "h6"):
            level = int(tag[1])
            self._in_heading = True
            self._heading_level = level
            self._flush("\n" + "#" * level + " ")

        # ── lists ──
        elif tag in ("ul", "ol"):
            self._list_depth += 1
        elif tag == "li":
            self._in_list_item = True
            indent = "  " * max(0, self._list_depth - 1)
            self._flush(f"\n{indent}- ")

        # ── tables (rendered as markdown tables) ──
        elif tag == "table":
            self._in_table = True
            self._table_rows = []
        elif tag == "tr":
            self._current_row = []
        elif tag in ("td", "th"):
            self._in_td = True
            self._cell_text = []

        # ── paragraphs ──
        elif tag == "p":
            pass  # handled at close

        # ── horizontal rules ──
        elif tag == "hr" or tag == "hr/":
            self._flush("\n---\n")

    def handle_endtag(self, tag: str) -> None:
        # ── page-header div close ──
        if tag == "div" and self._skip_block:
            self._skip_block = False
            self._current_label = None
            return

        if self._skip_block:
            return

        # ── div block close → newline ──
        if tag == "div":
            if self._current_label and self._current_label not in self._SKIP_LABELS:
                self._flush("\n\n")
            self._current_label = None
            return

        # ── inline formatting close ──
        if tag in ("b", "strong"):
            self._flush("**")
            if self._inline_tag_stack and self._inline_tag_stack[-1] in ("b", "strong"):
                self._inline_tag_stack.pop()
        elif tag in ("i", "em"):
            self._flush("*")
            if self._inline_tag_stack and self._inline_tag_stack[-1] in ("i", "em"):
                self._inline_tag_stack.pop()
        elif tag == "u":
            self._flush("*")
            if self._inline_tag_stack and self._inline_tag_stack[-1] == "u":
                self._inline_tag_stack.pop()

        # ── headings ──
        elif tag in ("h1", "h2", "h3", "h4", "h5", "h6"):
            self._in_heading = False
            self._heading_level = 0
            self._flush("\n")

        # ── lists ──
        elif tag in ("ul", "ol"):
            self._list_depth = max(0, self._list_depth - 1)
            if self._list_depth == 0:
                self._flush("\n")
        elif tag == "li":
            self._in_list_item = False

        # ── tables ──
        elif tag in ("td", "th"):
            self._in_td = False
            self._current_row.append("".join(self._cell_text).strip())
            self._cell_text = []
        elif tag == "tr":
            self._table_rows.append(self._current_row)
            self._current_row = []
        elif tag == "table":
            self._in_table = False
            self._flush(self._render_md_table(self._table_rows))
            self._table_rows = []

        # ── paragraphs ──
        elif tag == "p":
            self._flush("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_block:
            return
        if self._in_td:
            self._cell_text.append(data)
        else:
            self._flush(data)

    # self-closing tags like <br/> in Surya output
    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if self._skip_block:
            return
        if tag in ("br", "br/"):
            self._flush("\n")
        elif tag in ("hr", "hr/"):
            self._flush("\n---\n")

    # ── table rendering ──────────────────────────────────────────────

    @staticmethod
    def _render_md_table(rows: List[List[str]]) -> str:
        if not rows:
            return ""
        # normalise column count
        max_cols = max(len(r) for r in rows)
        for r in rows:
            while len(r) < max_cols:
                r.append("")
        lines: List[str] = []
        # header row
        header = rows[0]
        lines.append("| " + " | ".join(header) + " |")
        lines.append("| " + " | ".join("---" for _ in header) + " |")
        for row in rows[1:]:
            lines.append("| " + " | ".join(row) + " |")
        return "\n" + "\n".join(lines) + "\n"

    # ── public API ───────────────────────────────────────────────────

    def get_markdown(self) -> str:
        raw = "".join(self._parts)
        # collapse excessive blank lines
        raw = re.sub(r"\n{3,}", "\n\n", raw)
        return raw.strip() + "\n"


def html_to_markdown(html: str) -> str:
    """Convert Surya V2 HTML output to clean markdown.

    Parameters
    ----------
    html : str
        Full HTML string as produced by Surya's ``_save_combined_html()``.

    Returns
    -------
    str
        Normalised markdown text (headers, paragraphs, lists, tables).
    """
    parser = _SuryaHTMLToMarkdown()
    parser.feed(html)
    return parser.get_markdown()
