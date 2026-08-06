import json
import os
from bs4 import BeautifulSoup

def process_table_structure(item):
    """
    Category-unaware structure processor.
    Dynamically converts cells to <th> by mapping HTML cells to 2D coordinates
    and checking them against the ground-truth "header_indexes".
    """
    input_html = item.get("input_html", "")
    header_indexes = item.get("header_indexes", {})
    
    header_rows = set(header_indexes.get("rows", []))
    header_cols = set(header_indexes.get("columns", []))
    
    soup = BeautifulSoup(input_html, 'html.parser')
    table = soup.find('table')
    if not table:
        return input_html

    rows = table.find_all('tr')
    if not rows:
        return str(table)

    # Track 2D grid occupancy to handle rowspans and colspans accurately
    occupied = set()
    
    for r_idx, row in enumerate(rows):
        cells = row.find_all(['td', 'th'])
        c_idx = 0
        for cell in cells:
            # Find the next visually available grid slot in the current row
            while (r_idx, c_idx) in occupied:
                c_idx += 1
            
            rowspan = int(cell.get('rowspan', 1))
            colspan = int(cell.get('colspan', 1))
            
            # Mark the physical grid slots spanned by this cell as occupied
            for dr in range(rowspan):
                for dc in range(colspan):
                    occupied.add((r_idx + dr, c_idx + dc))
            
            # Check if any part of the cell spans into a header row or header column
            is_header_row = any((r_idx + dr) in header_rows for dr in range(rowspan))
            is_header_col = any((c_idx + dc) in header_cols for dc in range(colspan))
            
            if is_header_row or is_header_col:
                cell.name = 'th'
            else:
                cell.name = 'td'
                
            c_idx += colspan
            
    return str(table)

def generate_transformed_viewer(jsonl_path, output_html_path):
    css_styles = """
    <style>
        body {
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
            margin: 40px auto;
            max-width: 1200px;
            padding: 0 20px;
            background-color: #f8f9fa;
            color: #212529;
        }
        h1 {
            border-bottom: 2px solid #dee2e6;
            padding-bottom: 15px;
            color: #343a40;
        }
        .table-card {
            background: #ffffff;
            border: 1px solid #e3e6f0;
            border-radius: 6px;
            padding: 24px;
            margin-bottom: 35px;
            box-shadow: 0 0.15rem 1.75rem 0 rgba(58, 59, 69, 0.05);
        }
        .metadata {
            margin-bottom: 15px;
            font-size: 14px;
            border-bottom: 1px dashed #e3e6f0;
            padding-bottom: 10px;
        }
        .metadata-item {
            margin-bottom: 5px;
        }
        .label {
            font-weight: bold;
            color: #4e73df;
        }
        table {
            border-collapse: collapse;
            width: 100%;
            margin-top: 15px;
            font-size: 14px;
            background-color: #ffffff;
        }
        th, td {
            border: 1px solid #adb5bd;
            padding: 10px 12px;
            text-align: left;
        }
        th {
            background-color: #f1f3f5;
            font-weight: bold;
            color: #495057;
        }
    </style>
    """

    html_content = [
        "<!DOCTYPE html>",
        "<html>",
        "<head>",
        "    <meta charset='utf-8'>",
        "    <title>Transformed Input Tables Viewer</title>",
        css_styles,
        "</head>",
        "<body>",
        "    <h1>Transformed Input Tables (Generated Headers)</h1>"
    ]

    if not os.path.exists(jsonl_path):
        print(f"Error: The file '{jsonl_path}' was not found.")
        return

    count = 0
    with open(jsonl_path, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                data = json.loads(line)
                table_id = data.get("id", "N/A")
                category = data.get("category", "N/A")
                notes = data.get("notes", "N/A")
                
                transformed_html = process_table_structure(data)

                card_html = f"""
                <div class="table-card">
                    <div class="metadata">
                        <div class="metadata-item"><span class="label">Table ID:</span> {table_id}</div>
                        <div class="metadata-item"><span class="label">Category:</span> {category}</div>
                        <div class="metadata-item"><span class="label">Description:</span> {notes}</div>
                    </div>
                    <div class="table-wrapper">
                        {transformed_html}
                    </div>
                </div>
                """
                html_content.append(card_html)
                count += 1
            except Exception as e:
                print(f"Warning: Error processing line {line_num}: {e}")

    html_content.append("</body>")
    html_content.append("</html>")

    with open(output_html_path, 'w', encoding='utf-8') as out_f:
        out_f.write("\n".join(html_content))
    
    print(f"Successfully transformed and saved {count} tables to '{output_html_path}'.")

if __name__ == "__main__":
    input_file = r"C:\Users\Mohamed\Desktop\model_playground\data\golden\table_headers_indexed.jsonl"
    output_file = r"C:\Users\Mohamed\Desktop\model_playground\data\golden\table_headers_indexed_from_indexes.html"

    generate_transformed_viewer(input_file, output_file)