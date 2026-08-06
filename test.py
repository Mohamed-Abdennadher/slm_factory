import json
import os

def generate_table_viewer(jsonl_path, output_html_path):
    # CSS Styling for tables and containers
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
        /* Table Border and Alignment Styles */
        table {
            border-collapse: collapse;
            width: 100%;
            margin-top: 15px;
            font-size: 14px;
            background-color: #ffffff;
        }
        th, td {
            border: 1px solid #adb5bd; /* Clean visible borders */
            padding: 10px 12px;
            text-align: left;
        }
        th {
            background-color: #f1f3f5; /* Shaded background for header cells */
            font-weight: bold;
            color: #495057;
        }
        /* Highlight corner blank cells optionally */
        tr:first-child th:first-child, tr:first-child td:first-child {
            background-color: #f8f9fa;
        }
    </style>
    """

    html_content = [
        "<!DOCTYPE html>",
        "<html>",
        "<head>",
        "    <meta charset='utf-8'>",
        "    <title>Dataset Table Viewer</title>",
        css_styles,
        "</head>",
        "<body>",
        "    <h1>Dataset Table Visualization</h1>"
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
                output_html = data.get("output_html", "")

                card_html = f"""
                <div class="table-card">
                    <div class="metadata">
                        <div class="metadata-item"><span class="label">Table ID:</span> {table_id}</div>
                        <div class="metadata-item"><span class="label">Category:</span> {category}</div>
                        <div class="metadata-item"><span class="label">Description:</span> {notes}</div>
                    </div>
                    <div class="table-wrapper">
                        {output_html}
                    </div>
                </div>
                """
                html_content.append(card_html)
                count += 1
            except json.JSONDecodeError as e:
                print(f"Warning: Failed to parse line {line_num} due to JSONDecodeError: {e}")
            except Exception as e:
                print(f"Warning: Error processing line {line_num}: {e}")

    html_content.append("</body>")
    html_content.append("</html>")

    with open(output_html_path, 'w', encoding='utf-8') as out_f:
        out_f.write("\n".join(html_content))
    
    print(f"Successfully processed {count} tables and saved to '{output_html_path}'.")

if __name__ == "__main__":
    # Specify the path to your dataset file
    input_file = r"C:\Users\Mohamed\Desktop\model_playground\data\golden\table_headers_indexed.jsonl"  # Replace with your actual file name
    output_file = r"C:\Users\Mohamed\Desktop\model_playground\data\golden\table_headers_indexed_output_directly.html"

    generate_table_viewer(input_file, output_file)