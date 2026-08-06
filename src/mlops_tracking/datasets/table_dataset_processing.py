"""
table_dataset_preprocessing.py
------------------------------
Crops each table in table_headers.jsonl to a preview window
(first MAX_ROWS rows × first MAX_COLS columns) to reduce token
count before sending to the model. Handles colspan/rowspan by
clamping spans that extend beyond the crop boundary.

Produces both:
  - cropped input_html  (all <td>)
  - cropped output_html (with correct <th>/<td>)
so the evaluator can still score the model's output against the
cropped ground truth.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from bs4 import BeautifulSoup, Tag

MAX_ROWS = 4
MAX_COLS = 3

SRC_PATH = Path("data/golden/table_headers.jsonl")
DST_PATH = Path("data/golden/table_headers_cropped.jsonl")


def crop_table(html: str, max_rows: int = MAX_ROWS, max_cols: int = MAX_COLS) -> str:
    """
    Crop an HTML table to at most `max_rows` <tr> elements and
    `max_cols` grid-columns (taking colspan into account).

    Rowspan values that would extend past the crop are clamped.
    Colspan values that would extend past the crop are clamped.
    Cells that fall entirely outside the crop window are dropped.
    """
    soup = BeautifulSoup(html, "html.parser")
    table = soup.find("table")
    if not table:
        return html

    rows = table.find_all("tr")

    # ---- 1. Trim rows ----
    for tr in rows[max_rows:]:
        tr.decompose()

    rows = table.find_all("tr")  # refresh after decompose

    # ---- 2. Build a grid to figure out which cells to keep ----
    # We simulate the grid to track which physical column each cell
    # occupies, then drop / clamp anything beyond max_cols.
    n_rows = len(rows)
    # occupied[r][c] = True means grid position (r,c) is already
    # taken by a cell (or a rowspan/colspan continuation).
    occupied: list[list[bool]] = [[False] * 200 for _ in range(n_rows)]

    # First pass: record every cell's grid position + spans
    cell_info: list[list[dict]] = [[] for _ in range(n_rows)]

    for r_idx, tr in enumerate(rows):
        col_cursor = 0
        for cell in tr.find_all(["td", "th"]):
            # Skip to the next free column
            while col_cursor < 200 and occupied[r_idx][col_cursor]:
                col_cursor += 1

            rspan = int(cell.get("rowspan", 1))
            cspan = int(cell.get("colspan", 1))

            cell_info[r_idx].append({
                "tag": cell,
                "grid_col": col_cursor,
                "rowspan": rspan,
                "colspan": cspan,
            })

            # Mark occupied cells
            for dr in range(rspan):
                for dc in range(cspan):
                    if r_idx + dr < n_rows and col_cursor + dc < 200:
                        occupied[r_idx + dr][col_cursor + dc] = True

            col_cursor += cspan

    # ---- 3. Second pass: drop / clamp cells ----
    for r_idx, tr in enumerate(rows):
        for info in cell_info[r_idx]:
            cell_tag: Tag = info["tag"]
            gc = info["grid_col"]
            cs = info["colspan"]
            rs = info["rowspan"]

            if gc >= max_cols:
                # Entire cell is outside the crop → remove it
                cell_tag.decompose()
                continue

            # Clamp colspan so it doesn't exceed max_cols
            new_cs = min(cs, max_cols - gc)
            if new_cs != cs:
                if new_cs == 1:
                    del cell_tag["colspan"]
                else:
                    cell_tag["colspan"] = str(new_cs)

            # Clamp rowspan so it doesn't exceed remaining rows
            new_rs = min(rs, n_rows - r_idx)
            if new_rs != rs:
                if new_rs == 1:
                    if cell_tag.has_attr("rowspan"):
                        del cell_tag["rowspan"]
                else:
                    cell_tag["rowspan"] = str(new_rs)

    # Serialize back (compact, no extra whitespace)
    return str(table)


def insert_cropped_into_original(original_html: str, model_cropped_html: str, max_rows: int = MAX_ROWS, max_cols: int = MAX_COLS) -> str:
    """
    Takes the model's predicted HTML (which is a cropped table) and uses it
    to update the tags in the original, full HTML table.
    """
    orig_soup = BeautifulSoup(original_html, "html.parser")
    orig_table = orig_soup.find("table")
    if not orig_table:
        return original_html
        
    model_soup = BeautifulSoup(model_cropped_html, "html.parser")
    model_table = model_soup.find("table")
    if not model_table:
        return original_html # model failed to return a valid table

    # Find the cells in the original table that fall within the crop window
    rows = orig_table.find_all("tr")
    n_rows = len(rows)
    occupied = [[False] * 200 for _ in range(n_rows)]
    
    orig_cells_in_crop = []
    
    for r_idx, tr in enumerate(rows):
        if r_idx >= max_rows:
            break
            
        col_cursor = 0
        for cell in tr.find_all(["td", "th"]):
            while col_cursor < 200 and occupied[r_idx][col_cursor]:
                col_cursor += 1
                
            rspan = int(cell.get("rowspan", 1))
            cspan = int(cell.get("colspan", 1))
            
            if col_cursor < max_cols:
                # This cell is at least partially in the crop window
                orig_cells_in_crop.append(cell)
                
            for dr in range(rspan):
                for dc in range(cspan):
                    if r_idx + dr < n_rows and col_cursor + dc < 200:
                        occupied[r_idx + dr][col_cursor + dc] = True
                        
            col_cursor += cspan

    model_cells = model_table.find_all(["td", "th"])
    
    # If structural integrity of the crop is maintained, update tags
    if len(orig_cells_in_crop) == len(model_cells):
        for orig_c, model_c in zip(orig_cells_in_crop, model_cells):
            orig_c.name = model_c.name # e.g. 'td' -> 'th'
            
    return str(orig_table)
