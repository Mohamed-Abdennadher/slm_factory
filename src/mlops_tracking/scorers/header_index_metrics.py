"""
header_index_metrics.py

Metrics for scoring table header row / header column index detection.

Model output format
-------------------
Both ground truth and prediction are dicts with two keys:

    {
        "rows":    [integer, ...],   # 0-based indexes of header rows
        "columns": [integer, ...]    # 0-based indexes of header columns
    }

A row (or column) is either a header or it is not, so the full candidate
set is implicitly every index in the table's range.  This module scores
prediction as two independent set-matching problems -- one over row
indexes, one over column indexes.

Metrics included
----------------
    - header_index_f1          Precision / recall / F1 per axis (rows,
                               columns) plus a macro-combined F1.
    - header_index_accuracy    Binary-classification accuracy when table
                               dimensions are known (correctly classified
                               rows + correctly classified columns).
    - header_exact_match       1.0 only when both row and column sets are
                               identical to ground truth, 0.0 otherwise.
                               Also returns per-axis exact-match scores.

Why several metrics instead of one
----------------------------------
    - header_exact_match low, header_index_f1 high
        -> the model is finding most of the right headers but adding
           spurious ones (or missing a few).
    - header_index_f1 low for rows but high for columns
        -> row-header detection is the weak spot; column headers are fine.
    - header_index_accuracy low but header_index_f1 moderate
        -> the table is large and the model is missing by a small margin
           on many indexes; accuracy penalises every single non-header
           that is mis-classified, so it drops faster than F1.

Usage
-----
    from header_index_metrics import header_index_f1, header_exact_match

    gt   = {"rows": [0],       "columns": [0, 1]}
    pred = {"rows": [0, 2],    "columns": [0]}

    print(header_index_f1(gt, pred))
    print(header_exact_match(gt, pred))
"""

from __future__ import annotations

from typing import Any, Dict, List, Sequence, Set


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

def _to_set(seq: Sequence[int]) -> Set[int]:
    """Convert a sequence of integers to a set, silently deduplicating."""
    return set(seq)


def _set_precision_recall_f1(gt_set: Set[int], pred_set: Set[int]) -> Dict[str, float]:
    """
    Generic precision / recall / F1 for two sets of integers.

    Returns a dict with:
        precision, recall, f1, true_positives, false_positives, false_negatives
    """
    tp = len(gt_set & pred_set)
    fp = len(pred_set - gt_set)
    fn = len(gt_set - pred_set)

    precision = tp / (tp + fp) if (tp + fp) > 0 else (1.0 if not gt_set else 0.0)
    recall = tp / (tp + fn) if (tp + fn) > 0 else (1.0 if not pred_set else 0.0)
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
    }


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #

def header_index_f1(
    ground_truth: Dict[str, List[int]],
    predicted: Dict[str, List[int]],
) -> Dict[str, Any]:
    """
    Precision / recall / F1 for header row and column index detection.

    Each axis (rows, columns) is scored independently as a set-matching
    problem.  Duplicate indexes in either input are silently deduplicated.
    Missing "rows" or "columns" keys are treated as empty lists.

    Returns:
        {
            "rows":    {precision, recall, f1, tp, fp, fn},
            "columns": {precision, recall, f1, tp, fp, fn},
            "combined_f1": (row_f1 + col_f1) / 2.0,
        }
    """
    gt_rows = _to_set(ground_truth.get("rows", []))
    pred_rows = _to_set(predicted.get("rows", []))
    gt_cols = _to_set(ground_truth.get("columns", []))
    pred_cols = _to_set(predicted.get("columns", []))

    row_metrics = _set_precision_recall_f1(gt_rows, pred_rows)
    col_metrics = _set_precision_recall_f1(gt_cols, pred_cols)

    return {
        "rows": row_metrics,
        "columns": col_metrics,
        "combined_f1": (row_metrics["f1"] + col_metrics["f1"]) / 2.0,
    }


def header_index_accuracy(
    ground_truth: Dict[str, List[int]],
    predicted: Dict[str, List[int]],
    num_rows: int,
    num_cols: int,
) -> Dict[str, float]:
    """
    Binary-classification accuracy over every row and column index.

    For each row index 0 .. num_rows-1 we check whether the model correctly
    classified it as header / non-header.  Same for columns 0 .. num_cols-1.
    This requires knowing the table dimensions.

    Returns:
        {
            "rows":    fraction of rows correctly classified,
            "columns": fraction of columns correctly classified,
            "combined": fraction of all (rows + columns) correctly classified,
        }
    """
    gt_rows = _to_set(ground_truth.get("rows", []))
    pred_rows = _to_set(predicted.get("rows", []))
    gt_cols = _to_set(ground_truth.get("columns", []))
    pred_cols = _to_set(predicted.get("columns", []))

    row_correct = sum(
        1 for i in range(num_rows)
        if (i in gt_rows) == (i in pred_rows)
    )
    col_correct = sum(
        1 for j in range(num_cols)
        if (j in gt_cols) == (j in pred_cols)
    )

    total = num_rows + num_cols
    return {
        "rows": row_correct / num_rows if num_rows > 0 else 1.0,
        "columns": col_correct / num_cols if num_cols > 0 else 1.0,
        "combined": (row_correct + col_correct) / total if total > 0 else 1.0,
    }


def header_exact_match(
    ground_truth: Dict[str, List[int]],
    predicted: Dict[str, List[int]],
) -> Dict[str, float]:
    """
    Exact-match accuracy for header indexes.

    Returns 1.0 only when both the row set and the column set are identical
    to ground truth.  Also returns per-axis exact-match scores so you can
    see whether rows, columns, or both failed.
    """
    gt_rows = _to_set(ground_truth.get("rows", []))
    pred_rows = _to_set(predicted.get("rows", []))
    gt_cols = _to_set(ground_truth.get("columns", []))
    pred_cols = _to_set(predicted.get("columns", []))

    rows_match = gt_rows == pred_rows
    cols_match = gt_cols == pred_cols

    return {
        "exact_match": 1.0 if (rows_match and cols_match) else 0.0,
        "rows_match": 1.0 if rows_match else 0.0,
        "columns_match": 1.0 if cols_match else 0.0,
    }


# --------------------------------------------------------------------------- #
# Demo / self-test
# --------------------------------------------------------------------------- #

if __name__ == "__main__":
    gt = {"rows": [0], "columns": [0, 1]}

    # Perfect prediction
    pred_perfect = {"rows": [0], "columns": [0, 1]}
    print("--- Perfect prediction ---")
    print(header_index_f1(gt, pred_perfect))
    print(header_exact_match(gt, pred_perfect))
    print(header_index_accuracy(gt, pred_perfect, num_rows=5, num_cols=4))

    # Missing one column header, extra row header
    pred_mixed = {"rows": [0, 2], "columns": [0]}
    print("\n--- Mixed errors ---")
    print(header_index_f1(gt, pred_mixed))
    print(header_exact_match(gt, pred_mixed))
    print(header_index_accuracy(gt, pred_mixed, num_rows=5, num_cols=4))

    # Completely wrong
    pred_wrong = {"rows": [3, 4], "columns": [3]}
    print("\n--- Completely wrong ---")
    print(header_index_f1(gt, pred_wrong))
    print(header_exact_match(gt, pred_wrong))
    print(header_index_accuracy(gt, pred_wrong, num_rows=5, num_cols=4))