"""
Table Header Detection Pipeline — HuggingFace Colab version
Paste this into the 3rd cell of table_header_detection.ipynb
"""

import json, re, tempfile, shutil
import torch
import mlflow
from bs4 import BeautifulSoup
from pydantic import BaseModel, ValidationError
from typing import List
from transformers import AutoModelForCausalLM, AutoTokenizer

# ─── Pydantic schema ────────────────────────────────────────────────
class HeaderIndexes(BaseModel):
    rows: List[int]
    columns: List[int]

# ─── Hardcoded config ────────────────────────────────────────────────
MODEL_ID = "Qwen/Qwen3-4B-Thinking-2507"
MODEL_NAME = "qwen3_4b_thinking_2507"
INFERENCE_PARAMS = {
    "max_new_tokens": 2096,
    "temperature": 0.6,
    "top_p": 0.95,
    "top_k": 20,
    "do_sample": True,
}
GROUND_TRUTH_PATH = "table_headers_indexed.jsonl"  # adjust path for Colab

SYSTEM_PROMPT = """
You are a precise table-parsing agent. The input is a raw HTML table. Your job is to read the HTML markup and output which rows and columns are headers.

### How to read the HTML table
- Each `<tr>...</tr>` block is one **row**, from top to bottom.
- Inside each `<tr>`, every `<td>...</td>` or `<th>...</th>` is one **cell**, from left to right.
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

# ─── crop_table (same as local pipeline) ─────────────────────────────
def crop_table(html: str, max_rows: int = 8, max_cols: int = 8) -> str:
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


# ─── Strip <think>...</think> blocks from thinking models ─────────────
def strip_thinking(text: str) -> str:
    """Remove <think>...</think> blocks that Qwen thinking models emit."""
    return re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL).strip()


# ─── Load model ──────────────────────────────────────────────────────
print(f"Loading {MODEL_ID} ...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.bfloat16,
    device_map="auto",
    trust_remote_code=True,
)
model.eval()
print("Model loaded.")


def generate(prompt: str) -> str:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=INFERENCE_PARAMS["max_new_tokens"],
            temperature=INFERENCE_PARAMS["temperature"],
            top_p=INFERENCE_PARAMS["top_p"],
            top_k=INFERENCE_PARAMS["top_k"],
            do_sample=INFERENCE_PARAMS["do_sample"],
        )
    # decode only the new tokens
    new_tokens = output_ids[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True)


# ─── Read dataset ────────────────────────────────────────────────────
dataset = []
with open(GROUND_TRUTH_PATH, "r", encoding="utf-8") as f:
    for line in f:
        if line.strip():
            dataset.append(json.loads(line))
print(f"Loaded {len(dataset)} examples.")


# ─── MLflow setup ────────────────────────────────────────────────────
# Point to your local MLflow server exposed via ngrok:
#   1. Run `ngrok http 5000` on your local machine
#   2. Paste the ngrok URL below
mlflow.set_tracking_uri("https://PASTE_YOUR_NGROK_URL_HERE.ngrok-free.app")
exp_name = "table_header_detection"
experiment = mlflow.get_experiment_by_name(exp_name)
if not experiment:
    mlflow.create_experiment(exp_name)
mlflow.set_experiment(exp_name)

with mlflow.start_run(run_name=f"{MODEL_NAME}_header_detection") as run:

    # Tags
    mlflow.set_tag("model_name", MODEL_NAME)
    mlflow.set_tag("model_id", MODEL_ID)
    mlflow.set_tag("architecture", "qwen3")
    mlflow.set_tag("backend", "huggingface_transformers")
    mlflow.set_tag("app_type", "colab_gpu")
    mlflow.set_tag("quantization", "bf16")
    mlflow.set_tag("pipeline", "table_header_detection")
    mlflow.set_tag("is_cropped", True)
    mlflow.set_tag("project", "model_playground")
    mlflow.set_tag("domain", "document_understanding")
    mlflow.set_tag("task", "header_detection")

    # Params
    for k, v in INFERENCE_PARAMS.items():
        mlflow.log_param(f"inference_{k}", v)
    mlflow.log_param("system_prompt", SYSTEM_PROMPT)

    # Temp dir for artifacts
    tmp_dir = tempfile.mkdtemp(prefix="header_det_")
    predictions_path = f"{tmp_dir}/predictions.jsonl"
    details_path = f"{tmp_dir}/evaluation_details.json"

    # Generate predictions
    with open(predictions_path, "w", encoding="utf-8") as f_out:
        for i, example in enumerate(dataset):
            html = example.get("input_html", "")
            cropped_html = crop_table(html, max_rows=8, max_cols=8)
            prompt = f"HTML Table:\n{cropped_html}\n\nHeader Indexes JSON:"

            try:
                resp = generate(prompt)
                clean_text = strip_thinking(resp)
                clean_text = clean_text.replace("```json", "").replace("```", "").strip()

                try:
                    parsed = HeaderIndexes.model_validate_json(clean_text)
                    pred_idx = parsed.model_dump()
                except ValidationError:
                    match = re.search(r'\{.*\}', clean_text, re.DOTALL)
                    if match:
                        parsed = HeaderIndexes.model_validate_json(match.group(0))
                        pred_idx = parsed.model_dump()
                    else:
                        pred_idx = {"rows": [], "columns": []}
            except Exception as e:
                print(f"Error on {example.get('id')}: {e}")
                pred_idx = {"rows": [], "columns": []}

            pred_record = {"id": example.get("id"), "header_indexes": pred_idx}
            f_out.write(json.dumps(pred_record, ensure_ascii=False) + "\n")
            print(f"[{i+1}/{len(dataset)}] ID: {example.get('id')} -> {pred_idx}")

    # Evaluate
    print("\nEvaluating predictions...")
    metrics = evaluate(GROUND_TRUTH_PATH, predictions_path)

    # Log metrics
    overall = metrics.get("overall")
    if overall:
        mlflow.log_metric("exact_match_rate", overall.get("exact_match_rate", 0.0))
        mlflow.log_metric("combined_f1", overall.get("combined_f1", 0.0))
        mlflow.log_metric("row_f1", overall.get("row_f1", 0.0))
        mlflow.log_metric("col_f1", overall.get("col_f1", 0.0))

    # Log artifacts
    with open(details_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    mlflow.log_artifact(predictions_path)
    mlflow.log_artifact(details_path)
    shutil.rmtree(tmp_dir, ignore_errors=True)

    print(f"\nDone. MLflow run ID: {run.info.run_id}")
    print_report(metrics)
