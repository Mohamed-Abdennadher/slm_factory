import os
import sys
import json
import yaml
import re
import argparse
import tempfile
import mlflow
from bs4 import BeautifulSoup
from pydantic import ValidationError

# Setup paths to ensure we can import src modules
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.abspath(os.path.join(_SCRIPT_DIR, ".."))
sys.path.insert(0, _PROJECT_ROOT)
sys.path.insert(0, os.path.join(_PROJECT_ROOT, "src"))

from models.factory import ModelFactory
from pydantic_classes.internal_classes import HeaderIndexes
from mlops_tracking.evaluators.evaluate_header_indexes import evaluate

SYSTEM_PROMPT = """
You are a precise table-parsing agent. The input is a raw HTML table. Your job is to read the HTML markup and output which rows and columns are headers.

### How to read the HTML table
- Each `<tr>...</tr>` block is one **row**, from top to bottom.
- Inside each `<tr>`, every `<td>...</td>` is one **cell**, from left to right.
- **Column 0** = the first cell in every `<tr>`.
- **Column 1** = the second cell in every `<tr>`.
- **Column N** = the (N+1)th cell in every `<tr>`.
- A column is the vertical stack of cells at the same position across all rows.

### What is a header cell?
A header cell provides reference, label, or context for the metric cells around it.
- Descriptive labels: "Product", "Region", "Date", "Status"
- Names and categories: "Alice", "Electronics", "Q1 2024"
- Identifiers and references: account numbers ("1409"), IDs ("ID-502"), codes ("REF-2024")

### What is a data cell?
A data cell is a metric, measurement, amount, count, value, quantity, percentage, or score.
- Examples: "764", "286", "99.5%", "$1,200", "255 TND"

### How to identify header rows
A row is a header row when most of its cells are labels, names, identifiers, or references that describe the cells in the rows below it.
- A row like `<td>Revenue</td><td>Cost</td><td>Profit</td>` is a header row.
- A row like `<td>100</td><td>50</td><td>50</td>` is a data row.

### How to identify header columns
A column is the vertical stack of cells at the same position across all rows. Read them top-to-bottom.

A column is a header column when its cells are labels, names, identifiers, or references.
- If the **first cell** of a column is a descriptive label like "N° Compte", "ID", "Product", "Region", and the cells below it are identifiers or names ("1409", "4657", "Alice"), the entire column is a header column.
- If the **first cell** is a label like "Revenue" or "Cost" and the cells below are amounts ("764", "286"), the column is a **data column**, not a header.
- If the cells in a column are mostly amounts, percentages, or scores ("764", "147", "94"), it is a data column.

### Output
Return ONLY a valid JSON object. No markdown, no explanation, no preamble.

{"rows": [integer, ...], "columns": [integer, ...]}
"""

def crop_table(html: str, max_rows: int = 6, max_cols: int = 6) -> str:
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
                    "tag": cell, "grid_col": col_cursor, "rowspan": rspan, "colspan": cspan,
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


def main():
    parser = argparse.ArgumentParser(description="Table Header Detection Pipeline using SLMs")
    parser.add_argument("--model-name", type=str, required=True, help="Key in configs/models.yaml")
    parser.add_argument("--ground-truth", type=str, required=True, help="Path to ground truth JSONL")
    parser.add_argument("--experiment-key", type=str, default="table_header_detection",
                        help="Key in configs/mlflow_config.yaml experiments")
    args = parser.parse_args()

    # Load model configuration
    config_path = os.path.join(_PROJECT_ROOT, "configs", "models.yaml")
    with open(config_path, "r", encoding="utf-8") as f:
        config_data = yaml.safe_load(f)
    
    model_cfg = config_data.get("generation_models", {}).get(args.model_name)
    if not model_cfg:
        raise ValueError(f"Model '{args.model_name}' not found in {config_path}")

    # Load MLflow configuration
    mlflow_config_path = os.path.join(_PROJECT_ROOT, "configs", "mlflow_config.yaml")
    with open(mlflow_config_path, "r", encoding="utf-8") as f:
        mlflow_config = yaml.safe_load(f)
        
    tracking_uri = mlflow_config.get("tracking", {}).get("tracking_uri", "http://localhost:5000")
    mlflow.set_tracking_uri(tracking_uri)
    
    exp_cfg = mlflow_config.get("experiments", {}).get(args.experiment_key, {})
    exp_name = exp_cfg.get("name", args.experiment_key)
    exp_desc = exp_cfg.get("description", "Evaluation pipeline for extracting table header row/column indexes using a localized SLM.")
    exp_tags = exp_cfg.get("tags", {})
    
    # Enable system metrics logging if configured
    if mlflow_config.get("logging", {}).get("log_system_metrics", False):
        os.environ["MLFLOW_ENABLE_SYSTEM_METRICS_LOGGING"] = "true"

    # Set MLflow experiment
    experiment = mlflow.get_experiment_by_name(exp_name)
    if not experiment:
        mlflow.create_experiment(exp_name, tags={"mlflow.note.content": exp_desc})
    mlflow.set_experiment(exp_name)
    
    with mlflow.start_run(run_name=f"{args.model_name}_header_detection") as run:
        
        # 1. Log tags based on model configuration, MLflow config and judgment
        for k, v in exp_tags.items():
            mlflow.set_tag(k, v)
            
        mlflow.set_tag("model_name", args.model_name)
        mlflow.set_tag("architecture", model_cfg.get("architecture", "unknown"))
        mlflow.set_tag("backend", model_cfg.get("backend", "unknown"))
        mlflow.set_tag("app_type", model_cfg.get("app_type", "unknown"))
        mlflow.set_tag("quantization", model_cfg.get("quantization", "unknown"))
        mlflow.set_tag("pipeline", "table_header_detection")
        mlflow.set_tag("is_cropped", False)

        # 2. Log parameters
        inference_params = model_cfg.get("inference_params", {})
        for param, val in inference_params.items():
            mlflow.log_param(f"inference_{param}", val)
        # log the system prompt
        mlflow.log_param("system_prompt", SYSTEM_PROMPT)
        
        # 3. Initialize Model
        print(f"Loading model '{args.model_name}'...")
        model = ModelFactory.get_model(model_cfg)
        model.load()

        # 4. Read Dataset
        dataset = []
        with open(args.ground_truth, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    dataset.append(json.loads(line))

        print(f"Processing {len(dataset)} items...")
        
        # 5. Generate Predictions (write to a temp dir, then log to MLflow)
        tmp_dir = tempfile.mkdtemp(prefix="header_det_")
        predictions_path = os.path.join(tmp_dir, "predictions.jsonl")
        details_path = os.path.join(tmp_dir, "evaluation_details.json")

        with open(predictions_path, "w", encoding="utf-8") as f_out:
            for i, example in enumerate(dataset):
                html = example.get("input_html", "")
                cropped_html = crop_table(html, max_rows=8, max_cols=8)
                # Ask model for JSON schema structure
                prompt = f"{SYSTEM_PROMPT}\nHTML Table:\n{cropped_html}\n\nHeader Indexes JSON:\n"
                
                # Generate text
                try:
                    resp = model.generate(prompt)
                    clean_text = resp.replace("```json", "").replace("```", "").strip()
                    
                    # Ensure it complies with HeaderIndexes Pydantic model
                    try:
                        parsed = HeaderIndexes.model_validate_json(clean_text)
                        pred_idx = parsed.model_dump()
                    except ValidationError:
                        # Attempt regex fallback
                        match = re.search(r'\{.*\}', clean_text, re.DOTALL)
                        if match:
                            parsed = HeaderIndexes.model_validate_json(match.group(0))
                            pred_idx = parsed.model_dump()
                        else:
                            pred_idx = {"rows": [], "columns": []}
                except Exception as e:
                    print(f"Error on {example.get('id')}: {e}")
                    pred_idx = {"rows": [], "columns": []}
                
                # Save structured prediction
                pred_record = {
                    "id": example.get("id"),
                    "header_indexes": pred_idx
                }
                f_out.write(json.dumps(pred_record, ensure_ascii=False) + "\n")
                print(f"[{i+1}/{len(dataset)}] ID: {example.get('id')} -> {pred_idx}")

        # 6. Evaluate
        print("\nEvaluating predictions...")
        metrics = evaluate(args.ground_truth, predictions_path)
        
        # 7. Log metrics
        overall = metrics.get("overall")
        if overall:
            # We ONLY log exact_match_rate, combined_f1, row_f1, col_f1
            mlflow.log_metric("exact_match_rate", overall.get("exact_match_rate", 0.0))
            mlflow.log_metric("combined_f1", overall.get("combined_f1", 0.0))
            mlflow.log_metric("row_f1", overall.get("row_f1", 0.0))
            mlflow.log_metric("col_f1", overall.get("col_f1", 0.0))
        
        # 8. Save detailed metrics and log everything to MLflow (stored in mlruns/)
        with open(details_path, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2, ensure_ascii=False)

        mlflow.log_artifact(predictions_path)
        mlflow.log_artifact(details_path)

        # Clean up temp files (MLflow already copied them into mlruns/)
        import shutil
        shutil.rmtree(tmp_dir, ignore_errors=True)

        print(f"\nPipeline completed. Artifacts saved in mlruns/.")
        print(f"  MLflow run ID  : {run.info.run_id}")

if __name__ == "__main__":
    main()
