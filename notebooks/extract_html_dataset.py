import re
from bs4 import BeautifulSoup
from rapidfuzz import process, fuzz
import pandas as pd
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from data.golden.fin_word_dictionnary import header_elements_dict

YEAR_RE = re.compile(r"^(20(1[5-9]|2[0-9]|3[0-5]))$")   
PURE_NUMERIC_RE = re.compile(r"^[\d\s.,\-+%]+$")

def parse_table_to_grid(table_soup):
    trs = table_soup.find_all("tr")

    grid = {}   
    cells = []  

    for r, tr in enumerate(trs):
        c = 0
        for td in tr.find_all(["td", "th"]):
            while (r, c) in grid:          
                c += 1
            rowspan = int(td.get("rowspan", 1))
            colspan = int(td.get("colspan", 1))
            text = td.get_text(strip=True)
            cell = {
                "row_idx": r, "col_idx": c,
                "rowspan": rowspan, "colspan": colspan,
                "text": text,
                "is_header": int(td.name == "th") # 1 if th, 0 if td
            }
            cells.append(cell)
            for i in range(rowspan):
                for j in range(colspan):
                    grid[(r + i, c + j)] = cell
            c += colspan

    n_rows = len(trs)
    n_cols = (max(cc for _, cc in grid) + 1) if grid else 0
    return cells, grid, n_rows, n_cols

def extract_features(html, dictionary=None):
    dictionary = dictionary or header_elements_dict
    soup = BeautifulSoup(html, "html.parser")
    tables = soup.find_all("table")
    
    rows_out = []
    
    for table_idx, table in enumerate(tables):
        cells, grid, n_rows, n_cols = parse_table_to_grid(table)
        
        for cell in cells:
            r, c = cell["row_idx"], cell["col_idx"]
            text = cell["text"]
            stripped = text.strip()
            rowspan, colspan = cell["rowspan"], cell["colspan"]

            # ---- Structural ----
            row_norm = r / (n_rows - 1) if n_rows > 1 else 0.0
            col_norm = c / (n_cols - 1) if n_cols > 1 else 0.0

            # ---- Content ----
            is_pure_numeric = bool(stripped) and bool(PURE_NUMERIC_RE.match(stripped))
            is_year = bool(YEAR_RE.match(stripped))

            # ---- Dictionary / fuzzy match ----
            if stripped:
                # Heavily penalize pure numbers that aren't years (e.g. data cells)
                if is_pure_numeric and not is_year:
                    dict_score = 0.0
                else:
                    # Using fuzz.ratio instead of WRatio for stricter length/character matching
                    match = process.extractOne(stripped, dictionary, scorer=fuzz.ratio)
                    dict_score = match[1] if match else 0.0
            else:
                dict_score = 0.0

            # ---- Context (neighbors) ----
            above = grid.get((r - 1, c))
            left = grid.get((r, c - 1))
            right = grid.get((r, c + colspan))  

            # Use true label from HTML tags for neighbors instead of lookup heuristics
            above_is_header = int(above["is_header"]) if above else 0
            left_is_header = int(left["is_header"]) if left else 0
            right_is_pure_numeric = 0
            if right:
                rt = right["text"].strip()
                right_is_pure_numeric = int(bool(rt) and bool(PURE_NUMERIC_RE.match(rt)))

            feat = {
                # -- reference columns (not fed to the model) --
                "table_idx": table_idx,
                "row_idx": r,
                "col_idx": c,
                "text": text,
                
                # -- Target Label --
                "is_header": cell["is_header"],

                # -- 1. Structural (9) --
                "row_norm": round(row_norm, 4),
                "col_norm": round(col_norm, 4),
                "is_first_row": int(r == 0),
                "is_first_col": int(c == 0),
                "is_top_2_rows": int(r <= 1),
                "is_left_2_cols": int(c <= 1),
                "rowspan": rowspan,
                "colspan": colspan,
                "is_merged": int(rowspan > 1 or colspan > 1),

                # -- 2. Dictionary / fuzzy match (5) --
                "dict_score": round(dict_score/100, 1),
                "dict_match_high": int(dict_score >= 90),
                "dict_match_med": int(70 <= dict_score < 90),
                "dict_match_low": int(50 <= dict_score < 70),
                "is_year_in_dict": int(bool(YEAR_RE.match(stripped))),

                # -- 3. Content / text properties (6) --
                "text_length": len(text),
                "word_count": len(text.split()),
                "is_empty": int(not stripped),
                "is_all_caps": int(text.isupper() and len(text) > 2),
                "is_pure_numeric": int(is_pure_numeric),
                "has_numbers": int(bool(re.search(r"\d", text))),

                # -- 4. Context / neighbors (3) --
                "above_is_header": above_is_header,
                "left_is_header": left_is_header,
                "right_is_pure_numeric": right_is_pure_numeric,
            }
            rows_out.append(feat)

    return rows_out

if __name__ == "__main__":
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    html_path = os.path.join(project_root, "data", "golden", "tables_html.html")
    with open(html_path, "r", encoding="utf-8") as f:
        html_content = f.read()
    
    features = extract_features(html_content)
    df = pd.DataFrame(features)
    output_path = os.path.join(project_root, "data", "golden", "table_features.csv")
    df.to_csv(output_path, index=False)
    
    print(f"{len(features)} cells extracted from {df['table_idx'].nunique()} tables.")
    print(f"Features saved to {output_path}")
