import os
import sys
# Add 'src' to the path so internal imports like `from mlops_tracking...` work correctly
sys.path.insert(0, os.path.abspath("src"))

import json
import logging
from collections import defaultdict
import mlflow
from mlops_tracking.tracking import setup_mlflow, start_run, log_params_flat
from models.factory import ModelFactory
from mlops_tracking.scorers.html_table_metrics import evaluate_table

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

SYSTEM_PROMPT = (
"""
You are a precise HTML-parsing assistant. Your task is to analyze an input HTML table and convert only the header cells from <td> (or </td>) to <th> (or </th>).
Definitions and Identification Criteria
To accurately distinguish between header cells (<th>) and data cells (<td>), apply the following structural and semantic rules:
1. Column Headers (Horizontal Labels)
Location: Typically located in the first 
N
N
 rows (usually rows 1 to 3) at the top of the table.
Characteristics: Cells that define the metadata, variable names, categories, or units for the columns below them (e.g., "Date", "Employee Name", "Revenue ($)", "Status").
Spanned Headers: Rows containing colspan or rowspan attributes that group multiple sub-columns together are structural headers and must be converted to <th>.
Intersection Cells: The top-left corner cell(s) where row and column headers intersect (which may be blank or contain labels like "Metric / Year") must be treated as headers.
2. Row Headers (Vertical Indices / Row Keys)
Location: Typically the first 
N
N
 columns (usually column 0, sometimes columns 0 and 1) on the left side of the table.
Characteristics: Cells containing primary keys, unique identifiers, timestamps, dates, or categorical names used to look up or index the horizontal record. If the value in this cell identifies what the entire row represents, it is a row header.
Exclusions (Maintain as <td>): Do not classify a column as a row header if it contains dependent attributes, narrative descriptions, or quantitative metrics that vary based on the index (e.g., transactional values, notes, or secondary metrics).
3. Summary and Total Rows
In rows representing totals or summaries (e.g., "Total", "Average", "Subtotal"), only the label cell itself (e.g., the cell containing the word "Total") should be converted to <th>. The corresponding numeric calculations or summary values must remain <td>.
Transformation Rules
Tag Conversion: Change the opening <td tag to <th and the corresponding closing </td> tag to </th> only for identified header cells.
Attribute Preservation: Retain all original attributes within the modified tags exactly as they are (e.g., <td colspan="2" class="metric-style"> becomes <th colspan="2" class="metric-style">). You may add a scope="col" or scope="row" attribute if it helps clarify the header's orientation, but do not alter other existing attributes.
Structural Integrity Constraints
No Content Modification: Do not add, remove, translate, or alter any text, numbers, symbols, or whitespace inside the cells.
Structural Preservation: Keep all other HTML tags (such as <table>, <tr>, <thead>, <tbody>, <tfoot>, <p>, <span>, etc.) and their attributes entirely unchanged. Do not alter the order of rows or columns.
No Hallucinations: The layout, data, and hierarchy of the output table must match the input table.
Output Format
Return only the raw transformed HTML table code starting with <table> and ending with </table>. Do not wrap the output in markdown code blocks and do not include any conversational or explanatory text.
"""
)

def main():
    setup_mlflow("table_header_recognition_llm")
    
    # Example OpenRouter model name. 
    # Change this to whichever model you want to evaluate on OpenRouter.
    openrouter_model_name = "nvidia/nemotron-3-ultra-550b-a55b:free"
    run_name = f"openrouter_{openrouter_model_name.replace('/', '_')}_headers"
    
    with start_run("table_header_recognition", run_name=run_name) as run:
        mlflow.set_tag("evaluation_mode", "full_table_no_cropping")
        
        # Log Prompts
        user_prompt_template = "HTML Table:\n{input_html}\n\nCorrected HTML Table:\n"
        mlflow.set_tag("system_prompt", SYSTEM_PROMPT)
        mlflow.set_tag("user_prompt_template", user_prompt_template)
        mlflow.log_text(SYSTEM_PROMPT, "prompts/system_prompt.txt")
        mlflow.log_text(user_prompt_template, "prompts/user_prompt_template.txt")

        # 1. Load Model Config and Initialize
        logging.info("Configuring OpenRouter model...")
        openrouter_api_key = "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"
            
        model_cfg = {
            "backend": "api_server",
            "base_url": "https://openrouter.ai/api/v1",
            "api_key": openrouter_api_key,
            "model_name": openrouter_model_name,
            "inference_params": {
                "temperature": 0.1,
                "max_tokens": 4096
            }
        }

        log_params_flat(model_cfg)
        
        logging.info(f"Initializing OpenRouter model {openrouter_model_name} via ModelFactory...")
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
        
        output_html_path = "data/golden/model_predictions_openrouter.html"
        with open(output_html_path, "w", encoding="utf-8") as f:
            f.write("<html><head><meta charset='utf-8'><style>table, th, td {border: 1px solid black; border-collapse: collapse; padding: 5px;}</style></head><body>\n")
            f.write(f"<h1>Model Predictions ({openrouter_model_name})</h1>\n")
        
        for i, example in enumerate(dataset):
            category = example.get("category", "unknown")
            input_html = example.get("input_html", "")
            gt_html = example.get("output_html", "")
            
            logging.info(f"[{i+1}/{len(dataset)}] Evaluating table in category: {category}")
            
            # Prepare prompt
            prompt = f"HTML Table:\n{input_html}\n\nCorrected HTML Table:\n"
            
            # Generate prediction
            import time
            start_time = time.time()
            try:
                full_prompt = f"{SYSTEM_PROMPT}\n\n{prompt}"
                
                # Robust extraction just in case
                pred_text = model.generate(full_prompt)
                latency = time.time() - start_time
                pred_html = pred_text.replace("```html", "").replace("```", "").strip()
                
                if "<table" in pred_html:
                    pred_html = pred_html[pred_html.find("<table"):]
                if "</table>" in pred_html:
                    pred_html = pred_html[:pred_html.find("</table>") + 8]
                    
            except Exception as e:
                logging.error(f"Error generating for example {i}: {e}")
                pred_html = ""
                latency = 0.0
                
            # Append output to HTML file
            with open(output_html_path, "a", encoding="utf-8") as f:
                f.write(f"<h2>Example {example.get('id', i)} - Category: {category}</h2>\n")
                f.write("<h3>Ground Truth:</h3>\n")
                f.write(f"{gt_html}\n")
                f.write("<h3>Prediction:</h3>\n")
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
            
        json_path = "data/golden/category_metrics_breakdown_openrouter.json"
        if category_results:
            with open(json_path, 'w', encoding='utf-8') as output_file:
                json.dump(category_results, output_file, indent=4, ensure_ascii=False)
            
            # Log as MLflow artifact
            mlflow.log_artifact(json_path)
            logging.info(f"Saved and logged category breakdown artifact to {json_path}")

if __name__ == "__main__":
    main()
