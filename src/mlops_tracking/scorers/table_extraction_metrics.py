"""
table_metrics.py

Metrics for scoring table structure recognition (rows/columns/cell spans +
cell text) -- the table-specific subset pulled out of ocr_metrics.py.

No external dependencies (pure Python standard library).

Table representation -- IMPORTANT: pre-flattened physical grid
-----------------------------------------------------------------
A table is a list of rows, each row a list of cell dicts:
    {"text": str, "colspan": int (default 1), "rowspan": int (default 1)}

These functions assume the table has already been flattened into a dense
physical grid BEFORE being passed in: a spanning cell must be duplicated
across every position it physically covers, keeping its original
colspan/rowspan on each copy, rather than appearing once with a colspan/
rowspan attribute describing cells it doesn't literally occupy. This means
every row has the same length (the table's physical width), and a cell's
index within its row's Python list is always its true physical column --
no reconstruction needed at comparison time.

    Before flattening (raw, declared form -- do NOT pass this in):
        [{"text": "Name"}, {"text": "Score", "colspan": 2}],
        [{"text": "Alice"}, {"text": "90"}, {"text": "A"}],

    After flattening (physical grid -- this is what these functions expect):
        [{"text": "Name"}, {"text": "Score", "colspan": 2}, {"text": "Score", "colspan": 2}],
        [{"text": "Alice"}, {"text": "90"}, {"text": "A"}],

Why this matters: without flattening, comparing two tables by (row, col)
list-index breaks the moment ground truth and prediction disagree about
*how* a region was split into cell objects -- e.g. one merged colspan=2
header vs. two separate colspan=1 cells covering the same physical space.
That single earlier disagreement silently shifts every later cell's
list-index out of alignment with the other table's, even when later cells
are physically identical. Flattening up front removes that ambiguity: list
position and physical grid position are guaranteed to be the same thing.

Example (already flattened, as expected by every function below):
    table = [
        [{"text": "Name"}, {"text": "Score", "colspan": 2}, {"text": "Score", "colspan": 2}],
        [{"text": "Alice"}, {"text": "90"}, {"text": "A"}],
        [{"text": "Bob"},   {"text": "82"}, {"text": "B"}],
    ]

Metrics included
-----------------
    - teds_score               Tree-Edit-Distance-based Similarity (PubTabNet
                                style) -- one blended structure+content score,
                                tolerant of row/cell insertions and shifts.
    - table_cell_f1             Cell-level precision/recall/F1.
                                 position_aware=True  -> strict (row, col) match.
                                 position_aware=False -> content-only match,
                                 ignores where a cell ended up.
    - table_structure_accuracy  Fraction of cells with correct colspan/rowspan
                                 at the matching position (span/layout only,
                                 ignores text content entirely).
    - table_edit_distance / _row_edit_distance / _cell_cost
                                 Lower-level building blocks, exposed in case
                                 you want the raw edit distance or a
                                 text/span cost breakdown per cell pair.

Why several metrics instead of one
-----------------------------------
Each metric is deliberately blind to a different kind of error, so reading
them together diagnoses *what* went wrong, not just *that* something did:

    - table_cell_f1(position_aware=False) low  -> real OCR/content errors
    - table_cell_f1(position_aware=False) high but
      table_cell_f1(position_aware=True) low    -> content is right, but rows/
                                                    cells ended up shifted out
                                                    of their expected slots
    - table_structure_accuracy low              -> colspan/rowspan (layout)
                                                    detection is off
    - teds_score                                -> one top-line number that's
                                                    tolerant of shifts but
                                                    still penalizes real
                                                    structure/content errors

Usage
-----
    from table_metrics import teds_score, table_cell_f1, table_structure_accuracy

    gt   = [[{"text": "Name"}, {"text": "Score"}], [{"text": "Alice"}, {"text": "90"}]]
    pred = [[{"text": "Name"}, {"text": "Score"}], [{"text": "Alice"}, {"text": "90"}]]

    print(teds_score(gt, pred))
    print(table_cell_f1(gt, pred))
    print(table_structure_accuracy(gt, pred))
"""

from __future__ import annotations

import re
from typing import Any, Dict, Iterable, List, Sequence, Tuple


# --------------------------------------------------------------------------- #
# Minimal shared helpers (normally shared with ocr_metrics.py's text metrics;
# duplicated here so this file has zero dependency on the rest of that module)
# --------------------------------------------------------------------------- #

def _normalize(text: str, case_sensitive: bool = True, strip_whitespace: bool = True) -> str:
    if strip_whitespace:
        text = re.sub(r"\s+", " ", text).strip()
    if not case_sensitive:
        text = text.lower()
    return text


def levenshtein_distance(seq_a: Sequence, seq_b: Sequence) -> int:
    """
    Classic Levenshtein (edit) distance between two sequences
    (works for strings or lists of tokens).

    O(len(a) * len(b)) time, O(min(len(a), len(b))) space.
    """
    if seq_a == seq_b:
        return 0
    len_a, len_b = len(seq_a), len(seq_b)
    if len_a == 0:
        return len_b
    if len_b == 0:
        return len_a

    if len_a < len_b:
        seq_a, seq_b = seq_b, seq_a
        len_a, len_b = len_b, len_a

    previous_row = list(range(len_b + 1))
    for i, char_a in enumerate(seq_a, start=1):
        current_row = [i] + [0] * len_b
        for j, char_b in enumerate(seq_b, start=1):
            deletion = previous_row[j] + 1
            insertion = current_row[j - 1] + 1
            substitution = previous_row[j - 1] + (char_a != char_b)
            current_row[j] = min(deletion, insertion, substitution)
        previous_row = current_row

    return previous_row[len_b]


def precision_recall_f1(
    ground_truth_items: Iterable,
    predicted_items: Iterable,
    match_fn=None,
) -> Dict[str, float]:
    """
    Generic precision / recall / F1: matches predicted items to ground-truth
    items via match_fn(gt_item, pred_item) -> bool (defaults to equality).
    Uses greedy one-to-one matching: each ground-truth item can be matched to
    at most one predicted item and vice versa.
    """
    if match_fn is None:
        match_fn = lambda a, b: a == b

    gt_list = list(ground_truth_items)
    pred_list = list(predicted_items)

    matched_pred = [False] * len(pred_list)
    true_positives = 0

    for gt_item in gt_list:
        for i, pred_item in enumerate(pred_list):
            if not matched_pred[i] and match_fn(gt_item, pred_item):
                matched_pred[i] = True
                true_positives += 1
                break

    false_negatives = len(gt_list) - true_positives
    false_positives = len(pred_list) - true_positives

    precision = true_positives / len(pred_list) if pred_list else (1.0 if not gt_list else 0.0)
    recall = true_positives / len(gt_list) if gt_list else (1.0 if not pred_list else 0.0)
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "true_positives": true_positives,
        "false_positives": false_positives,
        "false_negatives": false_negatives,
    }


# --------------------------------------------------------------------------- #
# Table structure recognition metrics
# --------------------------------------------------------------------------- #

Cell = Dict[str, Any]
Row = List[Cell]
Table = List[Row]


def _cell_text(cell: Cell, normalize: bool = True, case_sensitive: bool = False) -> str:
    text = cell.get("text", "")
    if normalize:
        return _normalize(text, case_sensitive=case_sensitive)
    return text


def _cell_cost(
    cell_a: Cell,
    cell_b: Cell,
    normalize: bool = True,
    case_sensitive: bool = False,
) -> Dict[str, float]:
    """
    Cost breakdown between two cells, returned as separate components rather
    than blended into one number, so callers can see -- and weight -- text
    error and each kind of structural error independently:

        {"text_cost": ..., "row_span_mismatch": ..., "col_span_mismatch": ..., "total": ...}

    text_cost          -- normalized Levenshtein distance between
                           (optionally normalized) cell text, in [0, 1].
    row_span_mismatch  -- 1.0 if rowspan disagrees, else 0.0.
    col_span_mismatch  -- 1.0 if colspan disagrees, else 0.0.
    total              -- text_cost * 0.7 + (row_span_mismatch + col_span_mismatch) * 0.15,
                           provided as a convenience default combination for
                           algorithms (like the row/table edit distance
                           below) that need a single scalar to run min()
                           over. Callers who want a different weighting, or
                           who only care about one component, should use
                           text_cost / row_span_mismatch / col_span_mismatch
                           directly instead of total.
    """
    text_a = _cell_text(cell_a, normalize=normalize, case_sensitive=case_sensitive)
    text_b = _cell_text(cell_b, normalize=normalize, case_sensitive=case_sensitive)
    max_len = max(len(text_a), len(text_b), 1)
    text_cost = min(1.0, levenshtein_distance(text_a, text_b) / max_len)

    row_span_mismatch = 1.0 if cell_a.get("rowspan", 1) != cell_b.get("rowspan", 1) else 0.0
    col_span_mismatch = 1.0 if cell_a.get("colspan", 1) != cell_b.get("colspan", 1) else 0.0

    return {
        "text_cost": text_cost,
        "row_span_mismatch": row_span_mismatch,
        "col_span_mismatch": col_span_mismatch,
        "total": text_cost * 0.7 + (row_span_mismatch + col_span_mismatch) * 0.15,
    }


def _row_edit_distance(
    row_a: Row,
    row_b: Row,
    normalize: bool = True,
    case_sensitive: bool = False,
    penalize_span: bool = True,
) -> float:
    """
    Weighted edit distance between two rows of cells (insert/delete cost 1.0
    per cell). Substitution cost is _cell_cost's "total" by default, or
    text_cost alone if penalize_span=False (ignore markup/structure
    differences entirely, score content only).
    """
    n, m = len(row_a), len(row_b)
    if n == 0:
        return float(m)
    if m == 0:
        return float(n)

    dp = [[0.0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = float(i)
    for j in range(m + 1):
        dp[0][j] = float(j)

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = _cell_cost(row_a[i - 1], row_b[j - 1], normalize=normalize, case_sensitive=case_sensitive)
            sub_cost = cost["total"] if penalize_span else cost["text_cost"]
            dp[i][j] = min(
                dp[i - 1][j] + 1.0,          # delete cell from row_a
                dp[i][j - 1] + 1.0,          # insert cell from row_b
                dp[i - 1][j - 1] + sub_cost,  # substitute
            )
    return dp[n][m]


def table_edit_distance(
    table_a: Table,
    table_b: Table,
    normalize: bool = True,
    case_sensitive: bool = False,
    penalize_span: bool = True,
) -> float:
    """
    Edit distance between two tables, treating each row as a "super-token"
    whose substitution cost is itself the row-level cell edit distance
    (normalized by row length). Insert/delete cost for a whole row equals
    its cell count. This is a shallow-tree-aware stand-in for full generic
    tree edit distance, exploiting the fact that tables only have two levels
    of structure (rows, then cells).
    """
    n, m = len(table_a), len(table_b)
    if n == 0:
        return float(sum(len(r) for r in table_b))
    if m == 0:
        return float(sum(len(r) for r in table_a))

    dp = [[0.0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = dp[i - 1][0] + len(table_a[i - 1])
    for j in range(1, m + 1):
        dp[0][j] = dp[0][j - 1] + len(table_b[j - 1])

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            row_sub_cost = _row_edit_distance(
                table_a[i - 1], table_b[j - 1],
                normalize=normalize, case_sensitive=case_sensitive, penalize_span=penalize_span,
            )
            dp[i][j] = min(
                dp[i - 1][j] + len(table_a[i - 1]),   # delete row
                dp[i][j - 1] + len(table_b[j - 1]),   # insert row
                dp[i - 1][j - 1] + row_sub_cost,       # substitute row
            )
    return dp[n][m]


def teds_score(
    ground_truth_table: Table,
    predicted_table: Table,
    normalize: bool = True,
    case_sensitive: bool = False,
    penalize_span: bool = True,
) -> float:
    """
    TEDS-style (Tree-Edit-Distance-based Similarity) score, the standard
    metric for table structure + content recognition (as used for PubTabNet
    and similar table-recognition benchmarks):

        TEDS = 1 - edit_distance / max(num_nodes(gt), num_nodes(pred))

    where "nodes" here are counted as total cells across the table. Range
    [0, 1], higher is better. Cell text is normalized (whitespace collapsed,
    trimmed, lower-cased) by default before comparison, so formatting noise
    like a missing space doesn't get scored as a content error. Set
    penalize_span=False to score content only, ignoring colspan/rowspan
    differences entirely. This implementation approximates full tree edit
    distance using the row/cell structure above rather than a generic tree
    algorithm, which is exact for this two-level table structure.
    """
    n_nodes_gt = sum(len(r) for r in ground_truth_table)
    n_nodes_pred = sum(len(r) for r in predicted_table)
    denom = max(n_nodes_gt, n_nodes_pred, 1)
    distance = table_edit_distance(
        ground_truth_table, predicted_table,
        normalize=normalize, case_sensitive=case_sensitive, penalize_span=penalize_span,
    )
    return max(0.0, 1.0 - distance / denom)


def table_cell_f1(
    ground_truth_table: Table,
    predicted_table: Table,
    check_text: bool = True,
    normalize: bool = True,
    case_sensitive: bool = False,
    position_aware: bool = True,
) -> Dict[str, float]:
    """
    Cell-level precision/recall/F1.

    position_aware=True (default): matches purely on (row_index,
    col_index_within_row) position plus -- if check_text=True -- whether the
    normalized text at that position matches the ground truth. This is
    strict about *where* a cell sits: a single misaligned row (one extra or
    missing row above it) will cascade and fail every cell after it, even if
    every cell's content is actually correct just one row down. Use this
    when you specifically care about position (e.g. layout is expected to
    be pixel/grid-exact and any shift is itself a real error).

    position_aware=False: ignores row/col position entirely and matches
    cells purely by (normalized) text content, one-to-one, against the
    ground truth's multiset of cell texts -- so a table that's fully correct
    but has one row inserted/shifted no longer gets penalized for every cell
    after that point, only for the actual extra/missing content. This is the
    fairer choice when you want to know "did the right data end up in the
    table somewhere" rather than "is every cell in exactly the expected
    grid slot." Use table_structure_accuracy or teds_score alongside this if
    you still want a signal on layout/position correctness.

    check_text=False checks structural presence only (a cell exists at that
    position -- only meaningful when position_aware=True), independent of
    its content.
    """
    if not position_aware:
        gt_texts = [
            _cell_text(cell, normalize=normalize, case_sensitive=case_sensitive)
            for row in ground_truth_table for cell in row
        ]
        pred_texts = [
            _cell_text(cell, normalize=normalize, case_sensitive=case_sensitive)
            for row in predicted_table for cell in row
        ]
        return precision_recall_f1(gt_texts, pred_texts)

    def _flatten(table: Table) -> List[Tuple[int, int, str]]:
        flat = []
        for r_idx, row in enumerate(table):
            for c_idx, cell in enumerate(row):
                text = _cell_text(cell, normalize=normalize, case_sensitive=case_sensitive) if check_text else ""
                flat.append((r_idx, c_idx, text))
        return flat

    gt_cells = _flatten(ground_truth_table)
    pred_cells = _flatten(predicted_table)

    def _match(a, b):
        return a[0] == b[0] and a[1] == b[1] and (not check_text or a[2] == b[2])

    return precision_recall_f1(gt_cells, pred_cells, match_fn=_match)


def table_structure_accuracy(ground_truth_table: Table, predicted_table: Table) -> Dict[str, float]:
    """
    Precision/recall/F1 on cell spans, matched by plain (row_index,
    col_index) position -- i.e. did we get the grid shape right at each
    position, independent of whether the text inside is correct.

    This assumes the table has already been flattened so that spanning
    cells are duplicated across every physical position they cover (see
    module docstring): a {"text": "Score", "colspan": 2} cell becomes two
    {"text": "Score", "colspan": 2} entries at adjacent positions, so
    row-list index already equals true physical grid column -- no need to
    reconstruct a grid at comparison time. Feeding this un-flattened tables
    (raw colspan/rowspan without duplication) will silently misalign
    positions the moment a merge/split disagreement occurs between ground
    truth and prediction.

    A ground-truth position with no matching (same colspan/rowspan) position
    in the prediction counts as a false negative. A predicted position with
    no ground-truth match -- e.g. a hallucinated extra row/column -- counts
    as a false positive.
    """
    def _flatten(table: Table) -> List[Tuple[int, int, int, int]]:
        return [
            (r_idx, c_idx, cell.get("colspan", 1), cell.get("rowspan", 1))
            for r_idx, row in enumerate(table)
            for c_idx, cell in enumerate(row)
        ]

    gt_spans = _flatten(ground_truth_table)
    pred_spans = _flatten(predicted_table)

    return precision_recall_f1(gt_spans, pred_spans, match_fn=lambda a, b: a == b)


# --------------------------------------------------------------------------- #
# Demo / self-test
# --------------------------------------------------------------------------- #

if __name__ == "__main__":
    # Both tables are already flattened: the "Score" header (originally
    # colspan=2) is duplicated across both physical columns it covers,
    # keeping colspan=2 on each copy.
    gt_table: Table = [
        [{"text": "Name"}, {"text": "Score", "colspan": 2}, {"text": "Score", "colspan": 2}],
        [{"text": "Alice"}, {"text": "90"}, {"text": "A"}],
        [{"text": "Bob"}, {"text": "82"}, {"text": "B"}],
    ]
    pred_table: Table = [
        # extra/missing spaces + different case -- none of that should hurt
        # table_cell_f1 with normalize=True
        [{"text": " Name "}, {"text": "score", "colspan": 2}, {"text": "score", "colspan": 2}],
        [{"text": "Alice"}, {"text": "90"}, {"text": "a"}],
        [{"text": "Bob"}, {"text": "82"}, {"text": "B "}],
    ]

    print("--- Formatting-noise example (spaces/case, spans intact) ---")
    print(f"{'teds_score':30s}: {teds_score(gt_table, pred_table):.4f}")
    print(f"{'table_structure_accuracy (f1)':30s}: {table_structure_accuracy(gt_table, pred_table)['f1']:.4f}")
    for metric, value in table_cell_f1(gt_table, pred_table).items():
        print(f"{'cell_' + metric:30s}: {value}")

    print()
    print("--- Split-vs-merge example (pred split a merged header into 2 cells) ---")
    gt3: Table = [
        [{"text": "Header", "colspan": 2}, {"text": "Header", "colspan": 2}, {"text": "Extra"}],
        [{"text": "Alice"}, {"text": "90"}],
        [{"text": "waa"}, {"text": "bro"}, {"text": "A"}],

    ]
    pred3: Table = [
        # model disagreed about the merge: two independent colspan=1 cells
        # instead of one colspan=2 cell -- but "Extra" and row 2 are still
        # physically identical, since flattening keeps list-index == column
        [{"text": "Header", "colspan": 2}, {"text": "Header", "colspan": 2}, {"text": "Extra"}],
        [{"text": "Alice"}],
        [{"text": "waa"}, {"text": "bro"}],

    ]
    print(f"{'table_structure_accuracy':30s}: {table_structure_accuracy(gt3, pred3)}")
    print(f"{'table_cell_f1':30s}: {table_cell_f1(gt3, pred3)}")

    print()
    print("--- Row-shift example (extra row inserted, content otherwise correct) ---")
    gt2: Table = [
        [{"text": "Name"}, {"text": "Score"}],
        [{"text": "Alice"}, {"text": "90"}],
        [{"text": "Bob"}, {"text": "82"}],
    ]
    pred2: Table = [
        [{"text": "Name"}, {"text": "Score"}],
        [{"text": "EXTRA"}, {"text": "ROW"}],
        [{"text": "Alice"}, {"text": "90"}],
        [{"text": "Bob"}, {"text": "82"}],
    ]
    print(f"{'teds_score':30s}: {teds_score(gt2, pred2):.4f}")
    print(f"{'cell_f1 (position_aware=True)':30s}: {table_cell_f1(gt2, pred2, position_aware=True)['f1']:.4f}")
    print(f"{'cell_f1 (position_aware=False)':30s}: {table_cell_f1(gt2, pred2, position_aware=False)['f1']:.4f}")