import os
import sys
import re

# Add 'src' to the path so internal imports like `from mlops_tracking...` work correctly
sys.path.insert(0, os.path.abspath("src"))

import json
import logging
from collections import defaultdict
import mlflow
from mlops_tracking.tracking import setup_mlflow, start_run, log_params_flat
from mlops_tracking.utils.io import get_model_config
from models.factory import ModelFactory
from mlops_tracking.scorers.html_table_metrics import evaluate_table
from bs4 import BeautifulSoup

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

SYSTEM_PROMPT = (
"""
You are a precise data processing assistant. Your task is to identify table header cells and convert their tags from [c] to [h] in the provided custom bracket-notation table.

### Rules for Tag Conversion:
1. Identify all header cells (cells in the top rows that label columns, and/or cells in the leftmost columns that categorize rows).
2. Change the tag of these header cells from [c] to [h].
3. For example, "[c rs=2]LIBELLE" must become "[h rs=2]LIBELLE".
4. All non-header data cells must remain as [c].

### Strict Constraints:
1. Maintain absolute structural integrity. Do not add, remove, or rearrange any rows [r] or cells.
2. Do not alter, edit, or translate any text, numbers, punctuation, or spaces inside the cells.
3. Keep all attributes (such as rs for rowspan and cs for colspan) exactly as they are.
4. Do not attempt to complete, guess, or hallucinate missing data.
5. Output ONLY the raw converted bracket-notation text. Do not wrap the output in markdown code blocks (like ```) and do not include any introductory or explanatory text.
"""
)
model_name = "llama3.2_3b_instruct_q4"

def compress_html_table(html_string, max_rows=None):
    """
    Converts raw, bloated HTML into highly compressed MiniTable syntax.
    Slices the table to a maximum of `max_rows` to prevent token limits.
    If max_rows is None, it processes the entire table.
    """
    soup = BeautifulSoup(html_string, 'html.parser')
    rows = soup.find_all('tr')

    compressed_output = []

    # If max_rows is None, rows[:None] automatically takes the full list in Python,
    # but we can make it explicit for clarity.
    target_rows = rows[:max_rows] if max_rows is not None else rows
    
    for row in target_rows:
        row_str = "[r]"
        
        # Find both td and th cells in this row
        for cell in row.find_all(['td', 'th']):
            colspan = cell.get('colspan')
            rowspan = cell.get('rowspan')
            
            # Build the compressed cell attribute string
            attrs = []
            if colspan: 
                attrs.append(f"cs={colspan}")
            if rowspan: 
                attrs.append(f"rs={rowspan}")
                
            attr_str = " " + " ".join(attrs) if attrs else ""
            
            # Extract clean, stripped text inside the cell
            cell_text = cell.get_text(strip=True)
            
            # Map <th> to [h] and <td> to [c]
            tag_type = "h" if cell.name.lower() == "th" else "c"
            
            # Append the compressed cell representation
            row_str += f"[{tag_type}{attr_str}]{cell_text}"
            
        compressed_output.append(row_str)
        
    # Join without newlines to match your table_headers_md.json format
    return "".join(compressed_output)

def decompress_html_table(md_string):
    """
    Converts compressed MiniTable syntax back into a raw HTML table string.
    """
    if not md_string:
        return ""
        
    # Split by tags, keeping the tags in the resulting list
    parts = re.split(r'(\[.*?\])', md_string)
    
    html = ["<table>"]
    in_row = False
    in_cell_type = None  # Will be 'td' or 'th'
    
    for part in parts:
        if not part:
            continue
            
        if part == "[r]":
            # Close previous cell if open
            if in_cell_type:
                html.append(f"</{in_cell_type}>")
                in_cell_type = None
            # Close previous row if open
            if in_row:
                html.append("</tr>")
                
            html.append("<tr>")
            in_row = True
            
        elif part.startswith("[c") or part.startswith("[h"):
            # Close previous cell if open
            if in_cell_type:
                html.append(f"</{in_cell_type}>")
                
            is_header = part.startswith("[h")
            in_cell_type = "th" if is_header else "td"
            
            # Extract attributes like cs=2 rs=3
            attrs_str = part[2:-1].strip()
            attr_html = ""
            
            if attrs_str:
                attrs = attrs_str.split()
                for attr in attrs:
                    if attr.startswith("cs="):
                        val = attr.split("=")[1]
                        attr_html += f' colspan="{val}"'
                    elif attr.startswith("rs="):
                        val = attr.split("=")[1]
                        attr_html += f' rowspan="{val}"'
                        
            html.append(f"<{in_cell_type}{attr_html}>")
            
        else:
            # It's cell text data
            if in_cell_type:
                # Escape html chars just to be safe, though not strictly required if input is clean
                html.append(part)
                
    # Close dangling tags
    if in_cell_type:
        html.append(f"</{in_cell_type}>")
    if in_row:
        html.append("</tr>")
        
    html.append("</table>")
    return "".join(html)

def main():
    # 1. Setup MLflow with new experiment name
    experiment_name = "table_header_recognition_md"
    setup_mlflow(experiment_name)
    
    with start_run(experiment_name, run_name=f"{model_name}_md_headers") as run:
        mlflow.set_tag("evaluation_mode", "full_table_md_syntax")
        
        # Log Prompts
        user_prompt_template = "Markdown Table:\n{compressed_input}\n\nCorrected Markdown Table:\n"
        mlflow.set_tag("system_prompt", SYSTEM_PROMPT)
        mlflow.set_tag("user_prompt_template", user_prompt_template)
        mlflow.log_text(SYSTEM_PROMPT, "prompts/system_prompt.txt")
        mlflow.log_text(user_prompt_template, "prompts/user_prompt_template.txt")

        # 2. Load Model Config and Initialize
        logging.info("Loading model configuration...")
        try:
            model_cfg = get_model_config(model_name, category="generation_models")
        except Exception as e:
            # Fallback if io.py get_model_config is not implemented fully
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

        # 3. Load Dataset
        dataset_path = "data/golden/table_headers.jsonl"
        if not os.path.exists(dataset_path):
            raise FileNotFoundError(f"Dataset not found at {dataset_path}")
            
        logging.info(f"Loading dataset from {dataset_path}...")
        dataset = []
        with open(dataset_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    dataset.append(json.loads(line))
                    
        logging.info(f"Loaded {len(dataset)} examples.")

        # 4. Evaluate
        category_metrics = defaultdict(lambda: defaultdict(list))
        overall_metrics = defaultdict(list)
        
        # Save output predictions
        output_html_path = "data/golden/model_predictions_md.html"
        with open(output_html_path, "w", encoding="utf-8") as f:
            f.write("<html><head><meta charset='utf-8'><style>table, th, td {border: 1px solid black; border-collapse: collapse; padding: 5px;}</style></head><body>\n")
            f.write("<h1>Model Predictions (MD Syntax -> HTML)</h1>\n")
        
        for i, example in enumerate(dataset):
            category = example.get("category", "unknown")
            input_html = example.get("input_html", "")
            gt_html = example.get("output_html", "")
            
            logging.info(f"[{i+1}/{len(dataset)}] Evaluating table in category: {category}")
            
            # Prepare prompt using compressed MD format
            compressed_input = compress_html_table(input_html, max_rows=None)
            prompt = f"Markdown Table:\n{compressed_input}\n\nCorrected Markdown Table:\n"
            
            # Generate prediction
            import time
            start_time = time.time()
            try:
                full_prompt = f"{SYSTEM_PROMPT}\n\n{prompt}"
                
                # Model predicts the markdown syntax
                pred_text = model.generate(full_prompt)
                latency = time.time() - start_time
                
                # Clean up any potential markdown block wrappers
                pred_md = pred_text.replace("```markdown", "").replace("```", "").strip()
                
                # Decompress the generated MD back to HTML for structural evaluation
                pred_html = decompress_html_table(pred_md)
                    
            except Exception as e:
                logging.error(f"Error generating for example {i}: {e}")
                pred_html = ""
                latency = 0.0
                
            # Append output to HTML file for visual review
            with open(output_html_path, "a", encoding="utf-8") as f:
                f.write(f"<h2>Example {example.get('id', i)} - Category: {category}</h2>\n")
                f.write("<h3>Ground Truth:</h3>\n")
                f.write(f"{gt_html}\n")
                f.write("<h3>Prediction (Decompressed HTML):</h3>\n")
                f.write(f"{pred_html}\n")
                f.write("<hr>\n")
                
            # Compute metrics using the existing HTML metric function
            metrics = evaluate_table(gt_html, pred_html)
            
            # Add performance metrics
            metrics["latency_seconds"] = latency
            metrics["prompt_tokens"] = 0
            metrics["completion_tokens"] = 0
            metrics["total_tokens"] = 0
            metrics["tokens_per_second"] = 0.0
            
            if hasattr(model, "last_usage") and model.last_usage:
                metrics["prompt_tokens"] = model.last_usage.get("prompt_tokens", 0)
                metrics["completion_tokens"] = model.last_usage.get("completion_tokens", 0)
                metrics["total_tokens"] = model.last_usage.get("total_tokens", 0)
                if latency > 0:
                    metrics["tokens_per_second"] = metrics["completion_tokens"] / latency
            
            # Accumulate metrics
            for k, v in metrics.items():
                overall_metrics[k].append(v)
                category_metrics[category][k].append(v)

        with open(output_html_path, "a", encoding="utf-8") as f:
            f.write("</body></html>\n")

        # 5. Aggregate & Report
        logging.info("\n" + "="*50)
        logging.info("EVALUATION RESULTS")
        logging.info("="*50)
        
        def compute_aggregate_metrics(name, m_dict):
            count = len(m_dict["exact_match"])
            struct_pass = sum(m_dict["structural_integrity"])
            exact = sum(m_dict["exact_match"])
            
            avg = lambda k: sum(m_dict.get(k, [0])) / count if count > 0 else 0
            
            logging.info(f"\n--- {name} (N={count}) ---")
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

        # Process overall and log to MLflow Metrics
        overall_agg = compute_aggregate_metrics("OVERALL", overall_metrics)
        for k, v in overall_agg.items():
            if k not in ["category", "count"]:
                mlflow.log_metric(f"overall/{k}", v)
        
        # Process by category and save to JSON
        category_results = []
        for cat, m_dict in category_metrics.items():
            cat_agg = compute_aggregate_metrics(cat, m_dict)
            category_results.append(cat_agg)
            
        json_path = "data/golden/category_metrics_breakdown_md.json"
        if category_results:
            with open(json_path, 'w', encoding='utf-8') as output_file:
                json.dump(category_results, output_file, indent=4, ensure_ascii=False)
            
            # Log as MLflow artifact
            mlflow.log_artifact(json_path)
            logging.info(f"Saved and logged category breakdown artifact to {json_path}")

if __name__ == "__main__":
    main()
