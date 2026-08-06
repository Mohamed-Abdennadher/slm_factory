# %% [markdown]
# # MLOps Pipeline: Table Row Header Detection
# This notebook covers data understanding, model training with XGBoost, MLflow tracking, and model artifact management.

# %% [markdown]
# ## 1. Data Understanding
# Analyzing the full dataset (`row_header_dataset_full.csv`).

# %%
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Load full dataset
full_data_path = '../data/raw/row_header_dataset_full.csv'
if os.path.exists(full_data_path):
    df_full = pd.read_csv(full_data_path)
    print("Dataset Shape:", df_full.shape)
    display(df_full.head())
    
    print("\\nTarget Distribution (is_row_header):")
    print(df_full['is_row_header'].value_counts(normalize=True))
    
    # Plot target distribution
    plt.figure(figsize=(6,4))
    sns.countplot(data=df_full, x='is_row_header')
    plt.title('Distribution of is_row_header')
    plt.show()
else:
    print(f"Dataset not found at {full_data_path}")

# %% [markdown]
# ## 2. Setup and Data Preparation
# Loading the pre-split train, validation, and test sets. Setting up MLflow.

# %%
import mlflow
import xgboost as xgb
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import json
import shutil
import pickle

# Setup MLflow tracking
# Creates a local directory for tracking
mlflow.set_tracking_uri("../mlruns")
mlflow.set_experiment("table_header_detection")

# Load splits
def load_split(split_name):
    path = f'../data/raw/row_header_{split_name}_Xy.csv'
    df = pd.read_csv(path)
    X = df.drop(columns=['is_row_header'])
    y = df['is_row_header']
    return X, y

X_train, y_train = load_split('train')
X_val, y_val = load_split('val')
X_test, y_test = load_split('test')

print(f"Train size: {X_train.shape}, Val size: {X_val.shape}, Test size: {X_test.shape}")

# %% [markdown]
# ## 3. Model Training & MLflow Tracking
# Training XGBoost models with different hyperparameter combinations and logging them to MLflow.

# %%
# Define hyperparameter grid
params_grid = [
    {'max_depth': 3, 'learning_rate': 0.1, 'n_estimators': 50},
    {'max_depth': 5, 'learning_rate': 0.1, 'n_estimators': 100},
    {'max_depth': 5, 'learning_rate': 0.05, 'n_estimators': 150}
]

best_run_id = None
best_f1 = -1.0

print("Starting training runs...")
for params in params_grid:
    with mlflow.start_run():
        # Log parameters
        mlflow.log_params(params)
        
        # Train model
        model = xgb.XGBClassifier(**params, random_state=42)
        model.fit(X_train, y_train)
        
        # Evaluate on validation set
        y_val_pred = model.predict(X_val)
        val_acc = accuracy_score(y_val, y_val_pred)
        val_prec = precision_score(y_val, y_val_pred)
        val_rec = recall_score(y_val, y_val_pred)
        val_f1 = f1_score(y_val, y_val_pred)
        
        # Log metrics
        metrics = {
            "val_accuracy": val_acc,
            "val_precision": val_prec,
            "val_recall": val_rec,
            "val_f1": val_f1
        }
        mlflow.log_metrics(metrics)
        
        # Log model
        mlflow.xgboost.log_model(model, "model")
        
        print(f"Run completed. Params: {params} | Val F1: {val_f1:.4f}")
        
        if val_f1 > best_f1:
            best_f1 = val_f1
            best_run_id = mlflow.active_run().info.run_id

print(f"\\nBest Run ID: {best_run_id} with Val F1: {best_f1:.4f}")

# %% [markdown]
# ## 4. Model Comparison & Artifact Saving
# Compare the new best model with the previously saved model (if any) on the test set. Save if it's better.

# %%
# 1. Evaluate current best model on Test set
best_model_uri = f"runs:/{best_run_id}/model"
current_best_model = mlflow.xgboost.load_model(best_model_uri)

y_test_pred_curr = current_best_model.predict(X_test)
curr_test_f1 = f1_score(y_test, y_test_pred_curr)
print(f"Current Best Model Test F1: {curr_test_f1:.4f}")

# 2. Check for previously saved model
artifacts_dir = "../data/artifacts/models/table_header_detection"
model_file_path = os.path.join(artifacts_dir, "best_model.pkl")
metrics_file_path = os.path.join(artifacts_dir, "metrics.json")

prev_test_f1 = -1.0
if os.path.exists(model_file_path) and os.path.exists(metrics_file_path):
    with open(metrics_file_path, 'r') as f:
        prev_metrics = json.load(f)
        prev_test_f1 = prev_metrics.get("test_f1", -1.0)
    print(f"Previously Saved Model Test F1: {prev_test_f1:.4f}")
else:
    print("No previously saved model found.")

# 3. Compare and save if better
if curr_test_f1 > prev_test_f1:
    print("New model is better (or no previous model exists). Saving new model...")
    os.makedirs(artifacts_dir, exist_ok=True)
    
    # Save model via pickle
    with open(model_file_path, 'wb') as f:
        pickle.dump(current_best_model, f)
        
    # Save metrics
    best_metrics = {
        "run_id": best_run_id,
        "test_f1": curr_test_f1,
        "test_accuracy": accuracy_score(y_test, y_test_pred_curr)
    }
    with open(metrics_file_path, 'w') as f:
        json.dump(best_metrics, f, indent=4)
        
    print(f"Model and metrics saved to {artifacts_dir}")
else:
    print("Previously saved model is better. Not saving new model.")

# %% [markdown]
# ## 5. End-to-End HTML Table Evaluation
# Load the trained models and apply them to HTML tables to extract predicted headers and calculate layout metrics.

# %%
import json
import numpy as np
import pandas as pd
from bs4 import BeautifulSoup

def get_numeric_val(text):
    text = str(text).strip().replace(',', '').replace(' ', '')
    try:
        return float(text)
    except:
        return None

def extract_features(html_str, table_id="test"):
    soup = BeautifulSoup(html_str, 'html.parser')
    table = soup.find('table')
    if not table:
        return pd.DataFrame()

    rows = table.find_all('tr')
    n_rows = len(rows)
    
    occupied = [[False] * 200 for _ in range(n_rows)]
    cells = []
    
    for r_idx, tr in enumerate(rows):
        col_cursor = 0
        for cell in tr.find_all(['td', 'th']):
            while col_cursor < 200 and occupied[r_idx][col_cursor]:
                col_cursor += 1
                
            rspan = int(cell.get('rowspan', 1))
            cspan = int(cell.get('colspan', 1))
            text = cell.get_text(strip=True)
            
            cell_data = {
                'cell_id': f"cell_{r_idx}_{col_cursor}",
                'text': text,
                'r_idx': r_idx,
                'c_idx': col_cursor,
                'rowspan': rspan,
                'colspan': cspan,
                'is_th': cell.name == 'th'
            }
            cells.append(cell_data)
            
            for dr in range(rspan):
                for dc in range(cspan):
                    if r_idx + dr < n_rows and col_cursor + dc < 200:
                        occupied[r_idx + dr][col_cursor + dc] = True
            col_cursor += cspan

    n_cols = max((max((c['c_idx'] + c['colspan']) for c in cells)) if cells else 0, 1)
    if n_rows == 0 or n_cols == 0:
        return pd.DataFrame()

    table_num_count = sum(1 for c in cells if get_numeric_val(c['text']) is not None)
    global_numeric_density = table_num_count / len(cells) if cells else 0
    is_metric_table = 1 if global_numeric_density > 0.35 else 0

    features = []
    for c in cells:
        r = c['r_idx']
        col = c['c_idx']
        text = c['text']
        
        row_cells = [x for x in cells if x['r_idx'] <= r < x['r_idx'] + x['rowspan']]
        row_nums = [get_numeric_val(x['text']) for x in row_cells if get_numeric_val(x['text']) is not None]
        row_texts = [x['text'] for x in row_cells if get_numeric_val(x['text']) is None and x['text']]
        row_empty = sum(1 for x in row_cells if not x['text'])
        
        col_cells = [x for x in cells if x['c_idx'] <= col < x['c_idx'] + x['colspan']]
        col_nums = [get_numeric_val(x['text']) for x in col_cells if get_numeric_val(x['text']) is not None]
        col_texts = [x['text'] for x in col_cells if get_numeric_val(x['text']) is None and x['text']]
        col_empty = sum(1 for x in col_cells if not x['text'])

        row_numeric_ratio = len(row_nums) / len(row_cells) if row_cells else 0
        col_numeric_ratio = len(col_nums) / len(col_cells) if col_cells else 0

        f = {
            'cell_id': c['cell_id'],
            'text': text,
            'row_pct': r / max(n_rows - 1, 1),
            'col_pct': col / max(n_cols - 1, 1),
            'row_is_top_3': 1 if r < 3 else 0,
            'col_is_left_3': 1 if col < 3 else 0,
            'row_is_bottom_3': 1 if r >= n_rows - 3 else 0,
            'col_is_right_3': 1 if col >= n_cols - 3 else 0,
            'abs_idx': r,
            'has_colspan': 1 if c['colspan'] > 1 else 0,
            'has_rowspan': 1 if c['rowspan'] > 1 else 0,
            'row_has_colspan': 1 if any(x['colspan'] > 1 for x in row_cells) else 0,
            'col_has_rowspan': 1 if any(x['rowspan'] > 1 for x in col_cells) else 0,
            'row_empty_ratio': row_empty / len(row_cells) if row_cells else 0,
            'col_empty_ratio': col_empty / len(col_cells) if col_cells else 0,
            'row_numeric_ratio': row_numeric_ratio,
            'row_numeric_std': np.std(row_nums) if len(row_nums) > 1 else 0,
            'row_numeric_range': max(row_nums) - min(row_nums) if row_nums else 0,
            'row_is_sequential': 1 if len(row_nums) > 1 and all(row_nums[i] == row_nums[i-1]+1 for i in range(1, len(row_nums))) else 0,
            'row_unique_ratio': len(set(row_nums)) / len(row_nums) if row_nums else 0,
            'row_avg_num_len': np.mean([len(str(x).replace('.0','')) for x in row_nums]) if row_nums else 0,
            'col_numeric_ratio': col_numeric_ratio,
            'col_numeric_std': np.std(col_nums) if len(col_nums) > 1 else 0,
            'col_numeric_range': max(col_nums) - min(col_nums) if col_nums else 0,
            'col_is_sequential': 1 if len(col_nums) > 1 and all(col_nums[i] == col_nums[i-1]+1 for i in range(1, len(col_nums))) else 0,
            'col_unique_ratio': len(set(col_nums)) / len(col_nums) if col_nums else 0,
            'col_avg_num_len': np.mean([len(str(x).replace('.0','')) for x in col_nums]) if col_nums else 0,
            'row_text_ratio': len(row_texts) / len(row_cells) if row_cells else 0,
            'row_avg_text_len': np.mean([len(x) for x in row_texts]) if row_texts else 0,
            'col_text_ratio': len(col_texts) / len(col_cells) if col_cells else 0,
            'col_avg_text_len': np.mean([len(x) for x in col_texts]) if col_texts else 0,
            'row_metric_ratio': 0.0,
            'row_entity_ratio': 0.0,
            'row_avg_similarity': 0.0,
            'col_metric_ratio': 0.0,
            'col_entity_ratio': 0.0,
            'col_avg_similarity': 0.0,
            'global_numeric_density': global_numeric_density,
            'is_metric_table': is_metric_table,
            'table_id': table_id,
            'table_type': 'unknown',
            'is_row_header': 1 if c['is_th'] else 0,
            'is_col_header': 1 if c['is_th'] else 0
        }
        features.append(f)
        
    df = pd.DataFrame(features)
    for col in df.columns:
        df[col] = df[col].astype(str)
    return df

# %%
import os
import json
import pickle
from bs4 import BeautifulSoup
import sys
import time

sys.path.insert(0, os.path.abspath("../src"))
from mlops_tracking.scorers.html_table_metrics import evaluate_table

def apply_header_indexes(html_string, header_indexes):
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
            while col_cursor < 200 and occupied[r_idx][col_cursor]:
                col_cursor += 1
                
            rspan = int(cell.get('rowspan', 1))
            cspan = int(cell.get('colspan', 1))
            
            is_header_row = r_idx in rows_to_header
            is_header_col = any((col_cursor + dc) in cols_to_header for dc in range(cspan))
            
            if is_header_row or is_header_col:
                cell.name = 'th'
            else:
                cell.name = 'td'
                
            for dr in range(rspan):
                for dc in range(cspan):
                    if r_idx + dr < n_rows and col_cursor + dc < 200:
                        occupied[r_idx + dr][col_cursor + dc] = True
            col_cursor += cspan
            
    return str(table).replace('\\n', '')

# Load models
artifacts_dir = "../data/artifacts/models/table_header_detection"
row_model_path = os.path.join(artifacts_dir, 'best_model.pkl')
col_model_path = os.path.join(artifacts_dir, 'best_model_table_col_detection.pkl')

if os.path.exists(row_model_path) and os.path.exists(col_model_path):
    with open(row_model_path, 'rb') as f:
        row_model = pickle.load(f)
        
    with open(col_model_path, 'rb') as f:
        col_model = pickle.load(f)
else:
    print("Models not found. Make sure to train them first.")

dataset_path = "../data/golden/table_headers_indexed.jsonl"
dataset = []
if os.path.exists(dataset_path):
    with open(dataset_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                dataset.append(json.loads(line))
else:
    print(f"Dataset not found at {dataset_path}")

overall_metrics = {
    'exact_match': [], 'accuracy': [], 'precision': [], 'recall': [], 'f1': [],
    'row_header_f1': [], 'col_header_f1': [], 'latency_seconds': []
}

output_html_path = "../data/golden/xgb_model_predictions.html"
with open(output_html_path, "w", encoding="utf-8") as f:
    f.write("<html><head><style>table, th, td {border: 1px solid black; border-collapse: collapse; padding: 5px;}</style></head><body>\\n")
    f.write("<h1>XGBoost Predictions vs Ground Truth</h1>\\n")

cols_to_drop = ['cell_id', 'text', 'table_id', 'table_type', 'is_row_header', 'is_col_header']

if dataset and 'row_model' in locals():
    print(f"Starting evaluation of {len(dataset)} examples...")
    for i, example in enumerate(dataset):
        input_html = example.get("input_html", "")
        gt_html = example.get("output_html", "")
        
        start_time = time.time()
        
        df_features = extract_features(input_html, table_id=str(i))
        if df_features.empty:
            continue
            
        X_infer = df_features.drop(columns=[c for c in cols_to_drop if c in df_features.columns])
        try:
            X_infer = X_infer.astype(float)
        except Exception as e:
            pass
        
        row_preds = row_model.predict(X_infer)
        col_preds = col_model.predict(X_infer)
        
        pred_row_indices = set()
        pred_col_indices = set()
        
        for idx, row in df_features.iterrows():
            r_idx = int(row['cell_id'].split('_')[1])
            c_idx = int(row['cell_id'].split('_')[2])
            
            if col_preds[idx] == 1:
                pred_row_indices.add(r_idx)
            if row_preds[idx] == 1:
                pred_col_indices.add(c_idx)
                
        header_indexes = {
            "rows": sorted(list(pred_row_indices)),
            "columns": sorted(list(pred_col_indices))
        }
        
        latency = time.time() - start_time
        
        pred_html = apply_header_indexes(input_html, header_indexes)
        metrics = evaluate_table(gt_html, pred_html)
        metrics['latency_seconds'] = latency
        
        for k in overall_metrics.keys():
            if k in metrics:
                overall_metrics[k].append(metrics[k])
                
        with open(output_html_path, "a", encoding="utf-8") as f:
            f.write(f"<h2>Example {i}</h2>\\n")
            f.write("<h3>Ground Truth:</h3>\\n")
            f.write(f"{gt_html}\\n")
            f.write(f"<h3>Prediction (Indices: {json.dumps(header_indexes)}):</h3>\\n")
            f.write(f"{pred_html}\\n")
            f.write("<hr>\\n")
            
    with open(output_html_path, "a", encoding="utf-8") as f:
        f.write("</body></html>\\n")
        
    print("\\nEnd-to-End Evaluation Metrics:")
    for k, v in overall_metrics.items():
        avg = sum(v)/len(v) if len(v) > 0 else 0
        print(f"{k}: {avg:.4f}")

# %% [markdown]
# ## 6. Per-Cell Classification Evaluation
# Use the row_model (trained on cell-level features) to detect if *each* cell is a header, and apply headers on a per-cell basis.

# %%
def apply_per_cell_headers(html_string, cell_header_flags):
    """
    cell_header_flags is a dict: {(r_idx, c_idx): is_header (bool)}
    Applies headers per-cell rather than spanning whole rows/cols.
    """
    soup = BeautifulSoup(html_string, 'html.parser')
    table = soup.find('table')
    if not table:
        return html_string
        
    rows = table.find_all('tr')
    n_rows = len(rows)
    occupied = [[False] * 200 for _ in range(n_rows)]
    
    for r_idx, tr in enumerate(rows):
        col_cursor = 0
        for cell in tr.find_all(['td', 'th']):
            while col_cursor < 200 and occupied[r_idx][col_cursor]:
                col_cursor += 1
                
            rspan = int(cell.get('rowspan', 1))
            cspan = int(cell.get('colspan', 1))
            
            is_header = cell_header_flags.get((r_idx, col_cursor), False)
            
            if is_header:
                cell.name = 'th'
            else:
                cell.name = 'td'
                
            for dr in range(rspan):
                for dc in range(cspan):
                    if r_idx + dr < n_rows and col_cursor + dc < 200:
                        occupied[r_idx + dr][col_cursor + dc] = True
            col_cursor += cspan
            
    return str(table).replace('\\n', '')

per_cell_metrics = {
    'exact_match': [], 'accuracy': [], 'precision': [], 'recall': [], 'f1': [],
    'row_header_f1': [], 'col_header_f1': [], 'latency_seconds': []
}

per_cell_output_html = "../data/golden/xgb_model_predictions_per_cell.html"
with open(per_cell_output_html, "w", encoding="utf-8") as f:
    f.write("<html><head><style>table, th, td {border: 1px solid black; border-collapse: collapse; padding: 5px;}</style></head><body>\\n")
    f.write("<h1>XGBoost Per-Cell Predictions vs Ground Truth</h1>\\n")

if dataset and 'row_model' in locals():
    print(f"\\nStarting Per-Cell evaluation of {len(dataset)} examples...")
    for i, example in enumerate(dataset):
        input_html = example.get("input_html", "")
        gt_html = example.get("output_html", "")
        
        start_time = time.time()
        
        df_features = extract_features(input_html, table_id=str(i))
        if df_features.empty:
            continue
            
        X_infer = df_features.drop(columns=[c for c in cols_to_drop if c in df_features.columns])
        try:
            X_infer = X_infer.astype(float)
        except Exception as e:
            pass
        
        # Predict if each cell is a header using row_model
        cell_preds = row_model.predict(X_infer)
        
        cell_header_flags = {}
        for idx, row in df_features.iterrows():
            r_idx = int(row['cell_id'].split('_')[1])
            c_idx = int(row['cell_id'].split('_')[2])
            
            cell_header_flags[(r_idx, c_idx)] = (cell_preds[idx] == 1)
        
        latency = time.time() - start_time
        
        pred_html = apply_per_cell_headers(input_html, cell_header_flags)
        metrics = evaluate_table(gt_html, pred_html)
        metrics['latency_seconds'] = latency
        
        for k in per_cell_metrics.keys():
            if k in metrics:
                per_cell_metrics[k].append(metrics[k])
                
        with open(per_cell_output_html, "a", encoding="utf-8") as f:
            f.write(f"<h2>Example {i}</h2>\\n")
            f.write("<h3>Ground Truth:</h3>\\n")
            f.write(f"{gt_html}\\n")
            f.write("<h3>Per-Cell Prediction:</h3>\\n")
            f.write(f"{pred_html}\\n")
            f.write("<hr>\\n")
            
    with open(per_cell_output_html, "a", encoding="utf-8") as f:
        f.write("</body></html>\\n")
        
    print("\\nPer-Cell Evaluation Metrics:")
    for k, v in per_cell_metrics.items():
        avg = sum(v)/len(v) if len(v) > 0 else 0
        print(f"{k}: {avg:.4f}")
