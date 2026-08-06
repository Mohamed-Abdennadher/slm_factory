import os
import sys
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
from mlops_tracking.datasets.table_dataset_processing import crop_table, insert_cropped_into_original

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


SYSTEM_PROMPT = (
"""
You are a precise HTML-parsing assistant. Your task is to analyze an input HTML table and convert only the header cells from <td> (or </td>) to <th> (or </th>).

### Definitions:
- **Header Cells:** Cells in the top rows (usually the first 1 to 3 rows) and/or the leftmost columns (usually the first 1 to 2 columns) that contain labels, dates, category names, or metrics describing the data.
- **Data Cells:** Cells that contain the actual values, numbers, transactions, or target observations. These must remain as <td>.

### Transformation Rules:
1. Only rename the tags of identified header cells. Change opening `<td` tags to `<th` and closing `</td>` tags to `</th>`.
2. Maintain any existing attributes within the modified tags (e.g., `<td colspan="2" class="title">` must become `<th colspan="2" class="title">`).

### Critical Constraints (Strict Structural Integrity):
- Do not alter, add, remove, or translate any text, numbers, or whitespace inside the cells.
- Keep all other tags (such as `<table>`, `<tr>`, `<thead>`, `<tbody>`, etc.) and their attributes entirely unchanged.
- Do not drop, rewrite, or hallucinate any data. The table's visual and logical structure must remain identical to the input.

### Rules for Column Header vs. Row Index Identification:
1. **Primary Row Index (Column 0):** If the leftmost column (Column 0) contains the primary keys, unique indices, or categorical labels used to look up or identify the horizontal records, it must be classified as a header column.
2. **Structural Spans (Colspan):** A row containing a merged/spanned cell (often representing a status, placeholder, or missing data message) does not disrupt the table's vertical schema. The first cell of that row still serves as the primary row index and must be treated as a header.
3. **Index vs. Attribute:** Do not classify a column as a header if it contains metrics, attributes, or values that are dependent on the primary key in Column 0.
### Output Format:
Return ONLY the raw transformed HTML table code starting with <table> and ending with </table>. 
CRITICAL: Do not wrap the output in markdown code blocks (such as ```html or ```) and do not include any conversational or explanatory text.
"""
)
model_name = "qwen2_5_coder_3b_gguf"


def main():
    setup_mlflow("table_header_recognition")
    
    with start_run("table_header_recognition", run_name=f"{model_name}_headers") as run:
        mlflow.set_tag("evaluation_mode", "full_table_no_cropping")
        
        # Log Prompts
        user_prompt_template = "HTML Table:\n{cropped_input}\n\nCorrected HTML Table:\n"
        mlflow.set_tag("system_prompt", SYSTEM_PROMPT)
        mlflow.set_tag("user_prompt_template", user_prompt_template)
        mlflow.log_text(SYSTEM_PROMPT, "prompts/system_prompt.txt")
        mlflow.log_text(user_prompt_template, "prompts/user_prompt_template.txt")

        # 1. Load Model Config and Initialize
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

        # 2. Load Dataset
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

        # 3. Evaluate
        category_metrics = defaultdict(lambda: defaultdict(list))
        overall_metrics = defaultdict(list)
        
        output_html_path = "data/golden/model_predictions.html"
        with open(output_html_path, "w", encoding="utf-8") as f:
            f.write("<html><head><meta charset='utf-8'><style>table, th, td {border: 1px solid black; border-collapse: collapse; padding: 5px;}</style></head><body>\n")
            f.write("<h1>Model Predictions</h1>\n")
        
        for i, example in enumerate(dataset):
            category = example.get("category", "unknown")
            input_html = example.get("input_html", "")
            gt_html = example.get("output_html", "")
            
            """ # Crop the input to maximum 4 rows and 3 columns to save context and focus the task
            cropped_input = crop_table(input_html, max_rows=4, max_cols=3) """
            
            logging.info(f"[{i+1}/{len(dataset)}] Evaluating table in category: {category}")
            
            # Prepare prompt
            prompt = f"HTML Table:\n{input_html}\n\nCorrected HTML Table:\n"
            
            # Generate prediction
            import time
            start_time = time.time()
            try:
                full_prompt = f"{SYSTEM_PROMPT}\n\n{prompt}"
                
                # Since qwen_coder may output ```html blocks, let's be robust
                pred_text = model.generate(full_prompt)
                latency = time.time() - start_time
                pred_html = pred_text.replace("```html", "").replace("```", "").strip()
                
                # If the model didn't return a table, try to extract it
                if "<table" in pred_html:
                    pred_html = pred_html[pred_html.find("<table"):]
                if "</table>" in pred_html:
                    pred_html = pred_html[:pred_html.find("</table>") + 8]
                    
            except Exception as e:
                logging.error(f"Error generating for example {i}: {e}")
                pred_html = ""
                latency = 0.0
                
            """ # Stitch the cropped prediction back into the full original table
            pred_html = insert_cropped_into_original(input_html, pred_html, max_rows=4, max_cols=3)
            """
            # Append output to HTML file
            with open(output_html_path, "a", encoding="utf-8") as f:
                f.write(f"<h2>Example {example.get('id', i)} - Category: {category}</h2>\n")
                f.write("<h3>Ground Truth:</h3>\n")
                f.write(f"{gt_html}\n")
                f.write("<h3>Prediction (Full Reconstructed):</h3>\n")
                f.write(f"{pred_html}\n")
                f.write("<hr>\n")
                
            # Compute metrics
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
            
            # Accumulate
            for k, v in metrics.items():
                overall_metrics[k].append(v)
                category_metrics[category][k].append(v)

        with open(output_html_path, "a", encoding="utf-8") as f:
            f.write("</body></html>\n")

        # 4. Aggregate & Report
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
            
        json_path = "data/golden/category_metrics_breakdown.json"
        if category_results:
            with open(json_path, 'w', encoding='utf-8') as output_file:
                json.dump(category_results, output_file, indent=4, ensure_ascii=False)
            
            # Log as MLflow artifact
            mlflow.log_artifact(json_path)
            logging.info(f"Saved and logged category breakdown artifact to {json_path}")

if __name__ == "__main__":
    main()
