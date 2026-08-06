"""
evaluate_header_indexes.py

Pure evaluator for table header index predictions. Returns metrics as dicts.
NO MLflow, NO side effects. The caller (pipeline) handles logging.

Reads two JSONL files:
    - ground_truth.jsonl  (with "header_indexes", "category", "n_rows", "n_cols")
    - predictions.jsonl   (with "header_indexes")

Usage as module:
    from evaluate_header_indexes import evaluate
    results = evaluate("gt.jsonl", "pred.jsonl")
    # results == {"overall": {...}, "categories": [...], "scored": N, ...}

Usage as CLI:
    python evaluate_header_indexes.py --ground-truth gt.jsonl --predictions pred.jsonl
    # prints report and writes summary.json
"""

import json
from collections import defaultdict
from pathlib import Path
import sys
import os

# Add the 'src' directory to sys.path to resolve internal modules correctly
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_SRC_DIR = os.path.abspath(os.path.join(_SCRIPT_DIR, "..", ".."))
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from mlops_tracking.scorers.header_index_metrics import header_index_f1, header_exact_match, header_index_accuracy

def load_jsonl(path: str) -> list[dict]:
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def _avg(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def evaluate(ground_truth_path: str, predictions_path: str) -> dict:
    """
    Evaluate predictions against ground truth.

    Returns:
        {
            "overall": {
                "count": int,
                "exact_match_rate": float,
                "combined_f1": float,
                "row_f1": float,
                "col_f1": float,
                "row_precision": float,
                "row_recall": float,
                "col_precision": float,
                "col_recall": float,
                "rows_match_rate": float,
                "columns_match_rate": float,
                "row_accuracy": float | None,
                "col_accuracy": float | None,
                "combined_accuracy": float | None,
                "avg_row_tp": float,
                "avg_row_fp": float,
                "avg_row_fn": float,
                "avg_col_tp": float,
                "avg_col_fp": float,
                "avg_col_fn": float,
            },
            "categories": [
                {
                    "category": str,
                    "count": int,
                    # ... same keys as overall
                },
                ...
            ],
            "total_predictions": int,
            "scored": int,
            "missing_ground_truth": int,
        }
    """
    gt_records = load_jsonl(ground_truth_path)
    pred_records = load_jsonl(predictions_path)

    gt_by_id = {rec["id"]: rec for rec in gt_records}

    overall = defaultdict(list)
    by_category = defaultdict(lambda: defaultdict(list))
    scored = 0
    missing_gt = 0

    for pred in pred_records:
        ex_id = pred["id"]
        gt = gt_by_id.get(ex_id)

        if gt is None:
            missing_gt += 1
            continue

        category = gt.get("category", "unknown")
        gt_idx = gt.get("header_indexes", {"rows": [], "columns": []})
        pred_idx = pred.get("header_indexes", {"rows": [], "columns": []})

        f1 = header_index_f1(gt_idx, pred_idx)
        exact = header_exact_match(gt_idx, pred_idx)

        metrics = {
            "exact_match": exact["exact_match"],
            "rows_match": exact["rows_match"],
            "columns_match": exact["columns_match"],
            "combined_f1": f1["combined_f1"],
            "row_precision": f1["rows"]["precision"],
            "row_recall": f1["rows"]["recall"],
            "row_f1": f1["rows"]["f1"],
            "col_precision": f1["columns"]["precision"],
            "col_recall": f1["columns"]["recall"],
            "col_f1": f1["columns"]["f1"],
            "row_tp": f1["rows"]["true_positives"],
            "row_fp": f1["rows"]["false_positives"],
            "row_fn": f1["rows"]["false_negatives"],
            "col_tp": f1["columns"]["true_positives"],
            "col_fp": f1["columns"]["false_positives"],
            "col_fn": f1["columns"]["false_negatives"],
        }

        n_rows = gt.get("n_rows")
        n_cols = gt.get("n_cols")
        if n_rows is not None and n_cols is not None:
            acc = header_index_accuracy(gt_idx, pred_idx, n_rows, n_cols)
            metrics["row_accuracy"] = acc["rows"]
            metrics["col_accuracy"] = acc["columns"]
            metrics["combined_accuracy"] = acc["combined"]

        for key, val in metrics.items():
            overall[key].append(val)
            by_category[category][key].append(val)

        scored += 1

    def _aggregate(name: str, metrics_dict: dict) -> dict:
        count = len(metrics_dict["exact_match"])
        if count == 0:
            return None

        result = {
            "count": count,
            "exact_match_rate": _avg(metrics_dict["exact_match"]),
            "rows_match_rate": _avg(metrics_dict["rows_match"]),
            "columns_match_rate": _avg(metrics_dict["columns_match"]),
            "combined_f1": _avg(metrics_dict["combined_f1"]),
            "row_precision": _avg(metrics_dict["row_precision"]),
            "row_recall": _avg(metrics_dict["row_recall"]),
            "row_f1": _avg(metrics_dict["row_f1"]),
            "col_precision": _avg(metrics_dict["col_precision"]),
            "col_recall": _avg(metrics_dict["col_recall"]),
            "col_f1": _avg(metrics_dict["col_f1"]),
        }

        if "row_accuracy" in metrics_dict:
            result["row_accuracy"] = _avg(metrics_dict["row_accuracy"])
            result["col_accuracy"] = _avg(metrics_dict["col_accuracy"])
            result["combined_accuracy"] = _avg(metrics_dict["combined_accuracy"])
        else:
            result["row_accuracy"] = None
            result["col_accuracy"] = None
            result["combined_accuracy"] = None

        if name != "overall":
            result["category"] = name

        return result

    return {
        "overall": _aggregate("overall", overall),
        "categories": [
            _aggregate(cat, m) for cat, m in sorted(by_category.items())
        ],
        "total_predictions": len(pred_records),
        "scored": scored,
        "missing_ground_truth": missing_gt,
    }


def print_report(results: dict) -> None:
    """Pretty-print evaluation results to stdout."""
    overall = results["overall"]
    if not overall:
        print("No results to report.")
        return

    def _print_bucket(bucket: dict, label: str):
        print(f"\n--- {label} (N={bucket['count']}) ---")
        print(f"  Exact Match Rate:  {bucket['exact_match_rate']:.4f}")
        print(f"  Combined F1:       {bucket['combined_f1']:.4f}")
        print(f"  Row    P/R/F1:     {bucket['row_precision']:.4f} / {bucket['row_recall']:.4f} / {bucket['row_f1']:.4f}")
        print(f"  Col    P/R/F1:     {bucket['col_precision']:.4f} / {bucket['col_recall']:.4f} / {bucket['col_f1']:.4f}")
        if bucket.get("combined_accuracy") is not None:
            print(f"  Accuracy:          {bucket['combined_accuracy']:.4f}")

    print("=" * 50)
    print("EVALUATION RESULTS")
    print("=" * 50)

    _print_bucket(overall, "overall")
    for cat in results["categories"]:
        if cat:
            _print_bucket(cat, cat["category"])

    print(f"\nScored: {results['scored']} / {results['total_predictions']}")
    if results["missing_ground_truth"]:
        print(f"Missing GT: {results['missing_ground_truth']}")


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Evaluate header index predictions")
    parser.add_argument("--ground-truth", required=True, help="Path to ground truth JSONL")
    parser.add_argument("--predictions", required=True, help="Path to predictions JSONL")
    parser.add_argument("--output", default=None, help="Optional path to write summary JSON")
    args = parser.parse_args()

    results = evaluate(args.ground_truth, args.predictions)
    print_report(results)

    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        print(f"\nSaved summary to {args.output}")

    return results


if __name__ == "__main__":
    main()