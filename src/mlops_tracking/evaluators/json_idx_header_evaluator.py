import os
import sys
import re
import json
import logging
import time
from collections import defaultdict
from pydantic import BaseModel, ValidationError
from typing import List

# Add 'src' to the path so internal imports like `from mlops_tracking...` work correctly
sys.path.insert(0, os.path.abspath("src"))

import mlflow
from mlops_tracking.tracking import setup_mlflow, start_run, log_params_flat
from mlops_tracking.utils.io import get_model_config
from models.factory import ModelFactory
from mlops_tracking.scorers.html_table_metrics import evaluate_table
from bs4 import BeautifulSoup

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

class HeaderIndexes(BaseModel):
    rows: List[int]
    columns: List[int]

SYSTEM_PROMPT = """
You are a precise table-parsing agent. Your task is to analyze an HTML table and identify the 0-indexed rows and columns that serve as headers.

### Definitions:
- **Header Cells (Labels & References):** 
  - Typically contain words or descriptive labels.
  - Can contain numbers ONLY if those numbers act as unique keys, references, or identifiers (e.g., Year "2020", ID "50", Rank "1").
- **Data Cells (Metrics & Measurements):** 
  - Contain the actual values, quantities, percentages, or transaction details (e.g., Sales "344", Costs "29", Margin "506").

### Rules for Column and Row Headers:
1. **Primary Row Index (Column 0):** If the leftmost column serves as the lookup key or index for each row, it is a header column. 
2. **Structural Spans (Colspan/Rowspan):** A row containing a merged cell (such as a status message, placeholder, or "data unavailable" note) does not disrupt the table's vertical header schema. The leftmost cell of that row remains the row header.
3. **Never Classify the Entire Table as a Header:** A table must always contain data cells. Do not include rows or columns in the header lists if they contain quantitative metrics.

### Indexing Rules (0-Indexed):
- Rows are indexed from top (0) to bottom.
- Columns are indexed from left (0) to right based on the visual grid layout, accounting for spanned cells.

### Output Format:
Return ONLY a valid JSON object. Do not wrap the JSON in markdown code blocks (such as ```json) and do not include any preambles, notes, or explanations.

JSON Schema:
{
  "rows": [integer, ...],
  "columns": [integer, ...]
}
"""

model_name = "llama3.2_3b_instruct_q4"

def crop_table(html: str, max_rows: int = 6, max_cols: int = 6) -> str:
    """
    Crop an HTML table to at most `max_rows` rows and `max_cols` grid-columns.
    If None, takes the whole table.
    """
    soup = BeautifulSoup(html, "html.parser")
    table = soup.find("table")
    if not table:
        return html

    rows = table.find_all("tr")
    
    if max_rows is not None:
        for tr in rows[max_rows:]:
            tr.decompose()
        rows = table.find_all("tr")

    if max_cols is not None:
        n_rows = len(rows)
        occupied = [[False] * 200 for _ in range(n_rows)]
        cell_info = [[] for _ in range(n_rows)]

        for r_idx, tr in enumerate(rows):
            col_cursor = 0
            for cell in tr.find_all(["td", "th"]):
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

                for dr in range(rspan):
                    for dc in range(cspan):
                        if r_idx + dr < n_rows and col_cursor + dc < 200:
                            occupied[r_idx + dr][col_cursor + dc] = True

                col_cursor += cspan

        for r_idx, tr in enumerate(rows):
            for info in cell_info[r_idx]:
                cell_tag = info["tag"]
                gc = info["grid_col"]
                cs = info["colspan"]
                rs = info["rowspan"]

                if gc >= max_cols:
                    cell_tag.decompose()
                    continue

                new_cs = min(cs, max_cols - gc)
                if new_cs != cs:
                    if new_cs == 1:
                        del cell_tag["colspan"]
                    else:
                        cell_tag["colspan"] = str(new_cs)

                new_rs = min(rs, n_rows - r_idx)
                if new_rs != rs:
                    if new_rs == 1:
                        if cell_tag.has_attr("rowspan"):
                            del cell_tag["rowspan"]
                    else:
                        cell_tag["rowspan"] = str(new_rs)

    return str(table).replace('\n', '')


def apply_header_indexes(html_string, header_indexes):
    """
    Applies JSON header indexes (rows and columns) to an HTML table,
    converting matching cells to <th> and others to <td>.
    """
    soup = BeautifulSoup(html_string, 'html.parser')
    table = soup.find('table')
    if not table:
        return html_string
        
    rows_to_header = set(header_indexes.get("rows", []))
    cols_to_header = set(header_indexes.get("columns", []))
    
    rows = table.find_all('tr')
    n_rows = len(rows)
    occupied = [[False] * 200 for _ in range(n_rows)]
    
    for r_idx, tr in enumerate(rows):
        col_cursor = 0
        for cell in tr.find_all(['td', 'th']):
            # Find next available column
            while col_cursor < 200 and occupied[r_idx][col_cursor]:
                col_cursor += 1
                
            rspan = int(cell.get('rowspan', 1))
            cspan = int(cell.get('colspan', 1))
            
            # Check if this cell falls into a header row or column
            is_header_row = r_idx in rows_to_header
            is_header_col = any((col_cursor + dc) in cols_to_header for dc in range(cspan))
            
            if is_header_row or is_header_col:
                cell.name = 'th'
            else:
                cell.name = 'td'
                
            # Mark occupied
            for dr in range(rspan):
                for dc in range(cspan):
                    if r_idx + dr < n_rows and col_cursor + dc < 200:
                        occupied[r_idx + dr][col_cursor + dc] = True
                        
            col_cursor += cspan
            
    return str(table).replace('\n', '')

def main():
    experiment_name = "table_header_recognition_json_idx"
    setup_mlflow(experiment_name)
    
    with start_run(experiment_name, run_name=f"{model_name}_json_idx") as run:
        mlflow.set_tag("evaluation_mode", "json_index_extraction")
        
        # Log Prompts
        user_prompt_template = "HTML Table:\n{cropped_input}\n\nHeader Indexes JSON:\n"
        mlflow.set_tag("system_prompt", SYSTEM_PROMPT)
        mlflow.set_tag("user_prompt_template", user_prompt_template)
        mlflow.log_text(SYSTEM_PROMPT, "prompts/system_prompt.txt")
        mlflow.log_text(user_prompt_template, "prompts/user_prompt_template.txt")

        # 1. Load Model Config and Initialize
        logging.info("Loading model configuration...")
        try:
            model_cfg = get_model_config(model_name, category="generation_models")
        except Exception as e:
            import yaml
            with open("configs/models.yaml", "r", encoding="utf-8") as f:
                full_cfg = yaml.safe_load(f)
                model_cfg = full_cfg.get("generation_models", {}).get(model_name)
            
        if not model_cfg:
            raise ValueError("config not found in models.yaml")

        log_params_flat(model_cfg)
        
        logging.info("Initializing model via ModelFactory (API Server Backend)...")
        model = ModelFactory.get_model(model_cfg)
        model.load()

        # 2. Load Dataset
        dataset_path = "data/golden/table_headers_indexed.jsonl"
        if not os.path.exists(dataset_path):
            raise FileNotFoundError(f"Dataset not found at {dataset_path}")
            
        logging.info(f"Loading dataset from {dataset_path}...")
        dataset = []
        with open(dataset_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    dataset.append(json.loads(line))
                    
        logging.info(f"Loaded {len(dataset)} examples.")

        # 3. Evaluate
        category_metrics = defaultdict(lambda: defaultdict(list))
        overall_metrics = defaultdict(list)
        
        output_results_path = "data/golden/model_predictions_json_idx.jsonl"
        with open(output_results_path, "w", encoding="utf-8") as f:
            pass # clear file

        output_html_path = "data/golden/model_predictions_idx_html.html"
        with open(output_html_path, "w", encoding="utf-8") as f:
            f.write("<html><head><meta charset='utf-8'><style>table, th, td {border: 1px solid black; border-collapse: collapse; padding: 5px;}</style></head><body>\n")
            f.write("<h1>Model Predictions (JSON Index -> HTML)</h1>\n")
            
        for i, example in enumerate(dataset):
            category = example.get("category", "unknown")
            input_html = example.get("input_html", "")
            gt_html = example.get("output_html", "")
            gt_idx = example.get("header_indexes", {"rows": [], "columns": []})
            
            logging.info(f"[{i+1}/{len(dataset)}] Evaluating table in category: {category}")
            
            cropped_html = crop_table(input_html, max_rows=6, max_cols=6)
            prompt = f"HTML Table:\n{cropped_html}\n\nHeader Indexes JSON:\n"
            
            start_time = time.time()
            try:
                full_prompt = f"{SYSTEM_PROMPT}\n\n{prompt}"
                pred_text = model.generate(full_prompt)
                latency = time.time() - start_time
                
                # Cleanup potential markdown and parse JSON
                pred_clean = pred_text.replace("```json", "").replace("```", "").strip()
                
                # Parse with pydantic
                try:
                    parsed = HeaderIndexes.model_validate_json(pred_clean)
                    pred_idx = parsed.model_dump()
                    is_valid = True
                except ValidationError:
                    # Fallback Regex
                    match = re.search(r'\{.*\}', pred_clean, re.DOTALL)
                    if match:
                        try:
                            parsed = HeaderIndexes.model_validate_json(match.group(0))
                            pred_idx = parsed.model_dump()
                            is_valid = True
                        except ValidationError:
                            pred_idx = {"rows": [], "columns": []}
                            is_valid = False
                    else:
                        pred_idx = {"rows": [], "columns": []}
                        is_valid = False
                    
            except Exception as e:
                logging.error(f"Error generating for example {i}: {e}")
                pred_idx = {"rows": [], "columns": []}
                latency = 0.0
                is_valid = False
                
             # Apply header indexes to HTML to get predicted HTML
            pred_html = apply_header_indexes(input_html, pred_idx)
            
            # Use standard HTML metrics
            metrics = evaluate_table(gt_html, pred_html)
            metrics["latency_seconds"] = latency
            metrics["valid_json_structure"] = int(is_valid)
            metrics["prompt_tokens"] = 0
            metrics["completion_tokens"] = 0
            metrics["tokens_per_second"] = 0.0
            
            if hasattr(model, "last_usage") and model.last_usage:
                metrics["prompt_tokens"] = model.last_usage.get("prompt_tokens", 0)
                metrics["completion_tokens"] = model.last_usage.get("completion_tokens", 0)
                if latency > 0:
                    metrics["tokens_per_second"] = metrics["completion_tokens"] / latency
            
            for k, v in metrics.items():
                overall_metrics[k].append(v)
                category_metrics[category][k].append(v)
                
            with open(output_results_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({
                    "id": example.get("id", i),
                    "category": category,
                    "ground_truth_idx": gt_idx,
                    "prediction_idx": pred_idx,
                    "metrics": metrics,
                    "raw_output": pred_text
                }) + "\n")
        # Append output to HTML file for visual review
            with open(output_html_path, "a", encoding="utf-8") as f:
                f.write(f"<h2>Example {example.get('id', i)} - Category: {category}</h2>\n")
                f.write("<h3>Ground Truth:</h3>\n")
                f.write(f"{gt_html}\n")
                f.write(f"<h3>Prediction (Indices applied: {json.dumps(pred_idx)}):</h3>\n")
                f.write(f"{pred_html}\n")
                f.write("<hr>\n")
        with open(output_html_path, "a", encoding="utf-8") as f:
            f.write("</body></html>\n")
        # 4. Aggregate & Report
        logging.info("\n" + "="*50)
        logging.info("EVALUATION RESULTS")
        logging.info("="*50)
        
        def compute_aggregate_metrics(name, m_dict):
            count = len(m_dict["exact_match"])
            struct_pass = sum(m_dict.get("structural_integrity", [0]))
            exact = sum(m_dict["exact_match"])
            valid = sum(m_dict.get("valid_json_structure", [0]))
            
            avg = lambda k: sum(m_dict.get(k, [0])) / count if count > 0 else 0
            
            logging.info(f"\n--- {name} (N={count}) ---")
            logging.info(f"Valid JSON Structure Rate:    {valid}/{count} ({(valid/count)*100:.1f}%)")

            logging.info(f"Structural Integrity Gate Pass: {struct_pass}/{count} ({(struct_pass/count)*100:.1f}%)")
            logging.info(f"Full-Table Exact Match:       {exact}/{count} ({(exact/count)*100:.1f}%)")
            logging.info(f"Cell Tag Accuracy:            {avg('accuracy'):.4f}")
            logging.info(f"TH Precision:                 {avg('precision'):.4f}")
            logging.info(f"TH Recall:                    {avg('recall'):.4f}")
            logging.info(f"TH F1 Score:                  {avg('f1'):.4f}")
            logging.info(f"Row Header TH F1:             {avg('row_header_f1'):.4f}")
            logging.info(f"Col Header TH F1:             {avg('col_header_f1'):.4f}")
            logging.info(f"Avg Latency (s):              {avg('latency_seconds'):.2f}")
            logging.info(f"Tokens/sec:                   {avg('tokens_per_second'):.1f}")
            
            return {
                "category": name,
                "count": count,
                "valid_json_rate": valid/count if count else 0.0,
                "struct_gate_pass_rate": struct_pass/count if count else 0.0,
                "exact_match_rate": exact/count if count else 0.0,
                "accuracy": avg('accuracy'),
                "th_precision": avg('precision'),
                "th_recall": avg('recall'),
                "th_f1": avg('f1'),
                "row_hdr_f1": avg('row_header_f1'),
                "col_hdr_f1": avg('col_header_f1'),
                "avg_latency": avg('latency_seconds'),
                "avg_prompt_tokens": avg('prompt_tokens'),
                "avg_completion_tokens": avg('completion_tokens'),
                "avg_tokens_per_second": avg('tokens_per_second')
            }

        overall_agg = compute_aggregate_metrics("OVERALL", overall_metrics)
        for k, v in overall_agg.items():
            if k not in ["category", "count"]:
                mlflow.log_metric(f"overall/{k}", v)
        
        category_results = []
        for cat, m_dict in category_metrics.items():
            cat_agg = compute_aggregate_metrics(cat, m_dict)
            category_results.append(cat_agg)
            
        json_path = "data/golden/category_metrics_breakdown_json_idx.json"
        if category_results:
            with open(json_path, 'w', encoding='utf-8') as output_file:
                json.dump(category_results, output_file, indent=4, ensure_ascii=False)
            mlflow.log_artifact(json_path)
            logging.info(f"Saved and logged category breakdown artifact to {json_path}")
            
        mlflow.log_artifact(output_results_path)
        mlflow.log_artifact(output_html_path)

if __name__ == "__main__":
    main()
