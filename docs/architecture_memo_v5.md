# Fintech Extraction Pipeline — Architecture Memo v5

Supersedes v1–v4. Same core architecture (two-table system, ingestion-time
semantic canonicalization, non-agentic linear pipeline), with accuracy fixes
applied to the routing engine and schema, plus a plan to trial two candidate
routers for metric/reference classification — a trained encoder classifier
and SLM zero-shot prompting — head-to-head on the same labeled set rather
than committing to one upfront (Section 7). v5 adds unit-scale granularity,
threshold governance, reporting-date enforcement, SLM fallback heuristics,
review-queue surfacing, routing stability tracking, and a correction/
re-ingestion workflow.

---

## 1. Requirements

**Functional**
- Ingest complex French financial PDFs (CMF filings) with hierarchical, multi-row
  header tables.
- Convert raw HTML tables into correctly labeled `<th>` grids without a full SLM
  rewrite.
- Canonicalize free-text metric/entity/sector names ("Actif", "Total des Actifs",
  "Actifs Courants") to single canonical dimensions, without hardcoded rules.
- Route each table (or row) to the correct storage model: aggregatable
  time-series facts vs. flat qualitative records.
- Support SQL-native aggregation (`SUM`, `AVG`) and time-series charting across
  entities and years.
- Preserve enough provenance (source page, table, raw headers) to debug bad
  extractions.

**Non-functional**
- Hardware ceiling: RTX 3090 + 16 GB system RAM — SLM calls must be rare and
  small (coordinates only, not full-table rewrites).
- No agentic/multi-step LLM loops in the ingestion path — linear, deterministic,
  fast.
- Math safety: never let a `ratio_percentage` get summed, never blend period
  types in a time series.
- Nullable-by-default columns — partial/blank extractions must not crash
  ingestion.
- Self-maintaining dictionary (auto-creates new canonical terms) **with** a
  periodic human-reviewable consolidation pass — zero-maintenance growth alone
  causes silent fragmentation.

---

## 2. Pipeline Workflow

```mermaid
flowchart TD
    A[PDF Document] --> B[Docling / Surya OCR Extraction]
    B --> C[Raw HTML Table]
    C --> D[BeautifulSoup: strip CSS, compress to MiniTable format]
    D --> E[SLM Boundary Query - Qwen 4B<br/>returns top_rows / left_cols only]
    E --> F{Parse SLM response}
    F -->|Valid coordinates| G[Visual Grid Tracker: apply th tags<br/>via rowspan/colspan tracking]
    F -->|Unparseable / zero| G2[Fallback heuristic:<br/>top_rows=1, left_cols=1]
    G2 --> G
    G --> H[Cell Extraction: row/col header arrays per cell]
    H --> I{Routing Engine}
    I --> J[Regex: extract Year]
    I --> K[Trigram pre-filter + Vector match<br/>against semantic_dictionary]
    K --> L{Similarity above MATCH_THRESHOLD?}
    L -->|Yes| M[Resolve canonical_term, metric_type,<br/>parent_sector / parent_metric]
    L -->|No| N[Create new canonical_term<br/>flag needs_review = true]
    M --> O{Table / Row Route}
    N --> O
    J --> O
    O -->|metric_facts| P[(metric_facts)]
    O -->|reference_data| Q[(reference_data)]
    P --> R[Periodic job: consolidate<br/>near-duplicate canonical terms]
    P --> S[Periodic job: surface<br/>needs_review queue]
    Q --> S
```

### 2.1 SLM Boundary Fallback

The SLM boundary query (Step E) asks Qwen to return `top_rows` and `left_cols`
coordinates only — no full-table rewrite. If the response does not parse into
valid positive integers (e.g. the model returns prose, `top_rows: 0`, or
malformed JSON), the pipeline falls back to a safe default of
`top_rows=1, left_cols=1` and logs a warning. This keeps the pipeline linear
and deterministic without an agentic retry loop.

```python
DEFAULT_TOP_ROWS = 1
DEFAULT_LEFT_COLS = 1

def parse_boundary_response(response_text: str) -> tuple[int, int]:
    """Parse SLM boundary response, falling back to safe defaults."""
    try:
        import json
        parsed = json.loads(response_text)
        top_rows = int(parsed.get("top_rows", 0))
        left_cols = int(parsed.get("left_cols", 0))
        if top_rows < 1 or left_cols < 1:
            raise ValueError(f"Invalid boundary: top_rows={top_rows}, left_cols={left_cols}")
        return top_rows, left_cols
    except (json.JSONDecodeError, ValueError, TypeError) as e:
        logging.warning(f"SLM boundary parse failed ({e}), using defaults: "
                        f"top_rows={DEFAULT_TOP_ROWS}, left_cols={DEFAULT_LEFT_COLS}")
        return DEFAULT_TOP_ROWS, DEFAULT_LEFT_COLS
```

---

## 3. Routing Decision Tree

Three stages: the rule cascade runs today and generates weak labels; once
~200–300 labels exist, two candidate routers — a trained encoder classifier
and SLM zero-shot prompting — are evaluated head-to-head on the same
held-out labeled set; whichever wins on precision/recall (or a hybrid of
both, see Section 7) becomes the deployed router.

**Stage 1 — bootstrap weak labeler** (runs standalone until labels accumulate):

```mermaid
flowchart TD
    Start[Extracted table or row] --> PK{Primary-key column?<br/>keyword match AND >90% unique values}
    PK -->|Yes| Ref1[reference_data]
    PK -->|No| Density{Numeric density >= 40%?<br/>letter-free cell test}
    Density -->|No| Ref2[reference_data]
    Density -->|Yes| Time{Time dimension in headers?<br/>year regex or period keywords}
    Time -->|Yes| Facts2[metric_facts]
    Time -->|No| Ref3[reference_data]
```

**Stage 2, Candidate A — trained encoder classifier:**

```mermaid
flowchart TD
    Start[Extracted table or row] --> Feat[Compute features:<br/>MiniLM embedding of title+headers,<br/>numeric_density, pk_cardinality_ratio,<br/>keyword_hit, has_time_dimension,<br/>row_count, col_count]
    Feat --> Clf{Encoder classifier<br/>predict_proba}
    Clf -->|max prob >= 0.70| Route{Predicted class}
    Route -->|metric_facts| Facts[metric_facts]
    Route -->|reference_data| Ref[reference_data]
    Clf -->|max prob < 0.70| Tiebreak[SLM tie-breaker prompt]
    Tiebreak --> Facts
    Tiebreak --> Ref
    Facts -.corrected label.-> Retrain[(Labeled set)]
    Ref -.corrected label.-> Retrain
    Retrain -.periodic retrain.-> Clf
```

**Stage 2, Candidate B — SLM zero-shot:**

```mermaid
flowchart TD
    Start[Extracted table or row] --> Prompt[Prompt Qwen with table title<br/>+ headers + structural summary]
    Prompt --> Parse[Parse response: 'facts' or 'reference']
    Parse --> Facts3[metric_facts]
    Parse --> Ref4[reference_data]
    Facts3 -.logged vs. ground truth.-> Eval[(Evaluation set)]
    Ref4 -.logged vs. ground truth.-> Eval
```

**Why cardinality was added to the primary-key check:** header-keyword
matching alone (`'id', 'code', 'n°', 'nom'`) fires on legitimate metric tables
that include a "N° compte" line-item label column next to real time-series
data. A true primary key is also near-100% unique across rows; a label column
usually isn't. Requiring both signals avoids false-routing those tables to
`reference_data`.

**Why this is a trial, not a settled choice:** table forms vary per document
rather than following a fixed set of layouts, which argues for the SLM's
broad reasoning over arbitrary captions. But the structural features
(density, cardinality, time dimension) are computed fresh per table too —
they don't assume a fixed layout either. Which approach actually wins on
these documents is an empirical question, not a design judgment call, so
both get measured on the same held-out set (Section 7) before either is
deployed.

---

## 4. Data Model (SQL)

```sql
CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pg_trgm;

-- ============================================================
-- 0. Document-level metadata
-- ============================================================
CREATE TABLE documents (
    id                SERIAL PRIMARY KEY,
    entity_canonical  VARCHAR(100),
    document_type     VARCHAR(50),
    fiscal_year       INT,
    currency          VARCHAR(3) DEFAULT 'TND',
    unit_scale        NUMERIC DEFAULT 1,        -- default filing-level scale
                                                 -- e.g. 1000 if "en milliers de dinars"
    source_filename   TEXT,
    ingestion_date    TIMESTAMP DEFAULT now()
);

-- ============================================================
-- 1. Semantic Dictionary (the AI translator)
-- ============================================================
CREATE TABLE semantic_dictionary (
    raw_term          VARCHAR(255) PRIMARY KEY,
    canonical_term    VARCHAR(100) NOT NULL,
    dimension_type    VARCHAR(50) NOT NULL,      -- 'metric', 'entity', 'sector'
    parent_sector     VARCHAR(100),
    parent_metric     VARCHAR(100),
    metric_type       VARCHAR(50),               -- assigned once per canonical term
    CONSTRAINT chk_metric_type CHECK (
        metric_type IN ('currency', 'ratio_percentage', 'count_volume')
        OR metric_type IS NULL
    ),
    embedding         vector(384) NOT NULL,      -- all-MiniLM-L6-v2
    match_confidence  FLOAT,
    needs_review      BOOLEAN DEFAULT FALSE      -- true on auto-created terms
);

CREATE INDEX idx_vector_search ON semantic_dictionary
    USING hnsw (embedding vector_cosine_ops);
CREATE INDEX idx_trgm_search ON semantic_dictionary
    USING gin (raw_term gin_trgm_ops);

-- ============================================================
-- 2. Facts Table (quantitative / charts)
-- ============================================================
CREATE TABLE metric_facts (
    id                SERIAL PRIMARY KEY,
    document_id       INT NOT NULL REFERENCES documents(id),

    cell_value        NUMERIC,                   -- normalized absolute value
    unit_scale_override NUMERIC,                 -- per-row override; NULL = use documents.unit_scale
                                                 -- needed when a filing mixes scales
                                                 -- (e.g. balance sheet in thousands,
                                                 -- share counts in units)

    year              INT,
    reporting_date    DATE,                       -- enforced NOT NULL via application-layer
                                                 -- validator before insert (see Section 4.1)
    period            VARCHAR(10) DEFAULT 'FY',
    CONSTRAINT chk_periodicity CHECK (
        period IN ('Daily','Weekly','Monthly','Q1','Q2','Q3','Q4','S1','S2','FY')
    ),

    entity_canonical  VARCHAR(100),
    sector_canonical  VARCHAR(100),
    metric_canonical  VARCHAR(100),

    raw_row_headers   TEXT[],
    raw_col_headers   TEXT[],
    raw_table_title   TEXT,
    page_number       INT,
    table_index       INT,

    match_confidence  FLOAT,
    match_method      VARCHAR(20),               -- 'vector' | 'trgm' | 'new_canonical'
    needs_review      BOOLEAN DEFAULT FALSE,

    route_source      VARCHAR(20) DEFAULT 'rule_cascade',
                                                 -- 'rule_cascade' | 'encoder' | 'slm'
                                                 -- tracks which router version made this decision
    route_confidence  FLOAT,                     -- predict_proba or 1.0 for rule cascade

    extra_context     JSONB DEFAULT '{}'::jsonb
);

CREATE INDEX idx_facts_analytics ON metric_facts
    (metric_canonical, reporting_date, period, entity_canonical);
CREATE INDEX idx_facts_metadata ON metric_facts USING gin (extra_context);

-- ============================================================
-- 3. Reference Table (qualitative / lookup)
-- ============================================================
CREATE TABLE reference_data (
    id                     SERIAL PRIMARY KEY,
    document_id            INT NOT NULL REFERENCES documents(id),
    row_num                INT,
    page_number            INT,
    table_index            INT,

    table_title_canonical  VARCHAR(255),
    raw_table_title        TEXT,

    route_source           VARCHAR(20) DEFAULT 'rule_cascade',
    route_confidence       FLOAT,

    row_data               JSONB NOT NULL
);

CREATE INDEX idx_ref_data_search ON reference_data USING gin (row_data);
CREATE INDEX idx_ref_title_search ON reference_data (table_title_canonical);
```

### 4.1 Reporting Date Enforcement

The `reporting_date` column is intentionally nullable at the SQL level to avoid
crash-on-insert for partial extractions, but the ingestion code **must**
populate it before insert using the period→date mapping below. If it cannot
resolve a date, it sets `needs_review = true` and logs a warning — but still
inserts the row to avoid data loss.

**Period → date mapping rule** (enforced in the ingestion code before insert):

| period            | reporting_date rule                                                                              |
| -------------------| --------------------------------------------------------------------------------------------------|
| Monthly           | last day of that month                                                                           |
| Q1 / Q2 / Q3 / Q4 | Mar 31 / Jun 30 / Sep 30 / Dec 31                                                                |
| S1 / S2           | Jun 30 / Dec 31                                                                                  |
| FY                | Dec 31 (override per `documents.fiscal_year` if the entity's fiscal year isn't calendar-aligned) |
| Daily / Weekly    | exact date as stated                                                                             |

```python
from datetime import date
import calendar

def resolve_reporting_date(year: int, period: str, fiscal_year_end_month: int = 12) -> date | None:
    """
    Resolves a (year, period) pair to a concrete reporting_date.
    Returns None if resolution fails (caller must flag needs_review).
    """
    PERIOD_MAP = {
        'Q1': (3, 31), 'Q2': (6, 30), 'Q3': (9, 30), 'Q4': (12, 31),
        'S1': (6, 30), 'S2': (12, 31),
    }
    
    if not year:
        return None
        
    if period == 'FY':
        month = fiscal_year_end_month
        day = calendar.monthrange(year, month)[1]
        return date(year, month, day)
    
    if period in PERIOD_MAP:
        month, day = PERIOD_MAP[period]
        return date(year, month, day)
    
    if period == 'Monthly':
        # Caller must supply the month separately; return None to flag
        return None
    
    # Daily / Weekly: caller must supply the exact date
    return None
```

### 4.2 Unit Scale Resolution

Some CMF filings mix scales within the same document (e.g. balance sheet figures
in "milliers de dinars" alongside raw share counts). The resolution order is:

1. If `metric_facts.unit_scale_override` is not NULL → use it.
2. Otherwise → use `documents.unit_scale`.

```sql
-- View for queries: resolves the effective unit scale per row
CREATE VIEW metric_facts_resolved AS
SELECT mf.*,
       COALESCE(mf.unit_scale_override, d.unit_scale) AS effective_unit_scale,
       mf.cell_value * COALESCE(mf.unit_scale_override, d.unit_scale) AS normalized_value
FROM metric_facts mf
JOIN documents d ON mf.document_id = d.id;
```

---

## 5. Routing Engine v1 (Python, rule-based — bug-fixed)

This is the bootstrap version. It runs in production now, and doubles as the
weak-label generator for Section 7: every decision it makes gets logged and
becomes a pre-labeled training example, corrected by hand where wrong.

```python
import re

MATCH_THRESHOLD = 0.88   # Similarity threshold for dictionary matching.
                          # Too high → fragmentation (same metric splits into
                          # multiple canonical terms).
                          # Too low → false merges (distinct metrics collapse).
                          # Log as an MLflow param per ingestion run to trace
                          # threshold changes to quality shifts.

PK_KEYWORDS = ['visa', 'index', 'id', 'num', 'n°', 'code', 'adresse', 'name', 'nom']
PERIOD_KEYWORDS = ['q1', 'q2', 'q3', 'q4', 's1', 's2',
                    'trimestre', 'semestre', 'mensuel', 'annuel']
YEAR_PATTERN = r"\b(19|20)\d{2}\b"


def is_numeric_cell(val: str) -> bool:
    """
    Locale-agnostic numeric test. Avoids the multi-separator bug of trying to
    fully parse French-formatted numbers (e.g. '12.345.678,90') into a clean
    digit string before checking .isdigit().
    """
    s = str(val).strip()
    if not s:
        return False
    return any(c.isdigit() for c in s) and not any(c.isalpha() for c in s)


def looks_like_pk_column(values: list[str]) -> bool:
    """Cardinality check: a real primary key is ~unique across rows."""
    non_null = [v for v in values if v not in (None, "", "-")]
    if len(non_null) < 3:
        return False
    return len(set(non_null)) / len(non_null) > 0.9


def determine_table_route(raw_json_cells, raw_headers, first_col_values=None):
    """
    Returns 'metric_facts' or 'reference_data'.
    first_col_values: optional list of the table's first-column values, used
    for the cardinality check alongside the header-keyword check.
    """
    total_cells = len(raw_json_cells)
    flat_headers = " ".join(raw_headers).lower()

    # Check 1: primary key — keyword AND cardinality, not keyword alone
    keyword_hit = any(k in flat_headers for k in PK_KEYWORDS)
    cardinality_hit = looks_like_pk_column(first_col_values or [])
    has_primary_key = keyword_hit and cardinality_hit

    # Check 2: numeric density (fixed)
    numeric_cells = sum(1 for cell in raw_json_cells if is_numeric_cell(cell.get("value", "")))
    numeric_density = numeric_cells / total_cells if total_cells > 0 else 0

    # Check 3: time dimension (fixed loop variable bug)
    has_time_dimension = bool(
        re.search(YEAR_PATTERN, flat_headers)
        or any(p in flat_headers for p in PERIOD_KEYWORDS)
    )

    if has_primary_key:
        return "reference_data"
    if numeric_density < 0.40:
        return "reference_data"
    if numeric_density >= 0.40 and has_time_dimension:
        return "metric_facts"
    return "reference_data"
```

---

## 6. Maintenance Loop

Auto-creating canonical terms below the similarity threshold prevents
false merges, but it also means the *same* real metric can fragment into two
or three canonical terms if each phrasing lands just under the threshold
relative to each other. Run this periodically (weekly is reasonable at CMF
filing volumes) to surface likely duplicates for a quick manual merge:

```sql
-- Flags same-dimension canonical term pairs that are suspiciously close
-- to each other but were created as separate canons.
SELECT a.canonical_term, b.canonical_term, a.dimension_type,
       1 - (a.embedding <=> b.embedding) AS similarity
FROM semantic_dictionary a
JOIN semantic_dictionary b
  ON a.dimension_type = b.dimension_type
 AND a.canonical_term < b.canonical_term
WHERE 1 - (a.embedding <=> b.embedding) > 0.80
  AND a.canonical_term != b.canonical_term
ORDER BY similarity DESC;
```

### 6.1 Review Queue

Rows returned by `needs_review = true` (new terms created below threshold)
and rows from this consolidation query form the same review queue. To surface
it, create a view that unions both sources:

```sql
-- Unified review queue: auto-created terms + near-duplicate canonical pairs
CREATE VIEW review_queue AS

-- 1. Newly auto-created terms awaiting human confirmation
SELECT 'new_term' AS review_type,
       raw_term AS item_a,
       canonical_term AS item_b,
       dimension_type,
       match_confidence AS similarity,
       NULL AS embedding_similarity
FROM semantic_dictionary
WHERE needs_review = true

UNION ALL

-- 2. Near-duplicate canonical terms that may need merging
SELECT 'near_duplicate' AS review_type,
       a.canonical_term AS item_a,
       b.canonical_term AS item_b,
       a.dimension_type,
       NULL AS similarity,
       1 - (a.embedding <=> b.embedding) AS embedding_similarity
FROM semantic_dictionary a
JOIN semantic_dictionary b
  ON a.dimension_type = b.dimension_type
 AND a.canonical_term < b.canonical_term
WHERE 1 - (a.embedding <=> b.embedding) > 0.80
  AND a.canonical_term != b.canonical_term

ORDER BY review_type, similarity DESC NULLS LAST;
```

Surface this view in a periodic report — either as a CSV artifact logged to
MLflow after each ingestion batch, or as a lightweight admin page. The key
requirement is that no `needs_review` row goes unnoticed indefinitely.

---

## 7. Routing v2 — Candidate Routers: Encoder Classifier vs. SLM Zero-Shot

**Plan:** once ~200–300 rows are hand-labeled, evaluate two candidates
head-to-head on the same held-out set rather than committing to one upfront.

**Candidate A — trained classifier head on a frozen encoder.** Not a
fine-tuned decoder/generative LLM — Qwen (at any size, 1B included) is
architected to generate tokens; forcing it to output "facts"/"reference" pays
for autoregressive machinery to produce one bit of information. An encoder
(you already have `all-MiniLM-L6-v2` resident for the semantic dictionary)
produces a single fixed-size representation of the whole table specifically
so a lightweight head can classify it — that's the architecture's actual job.

**Feature schema** — concatenate the MiniLM embedding with the structural
signals already computed in Section 5, rather than discarding them:

| feature | source |
|---|---|
| `embedding` (384-dim) | MiniLM on `table_title + flattened headers` |
| `numeric_density` | existing `is_numeric_cell` pass |
| `pk_cardinality_ratio` | existing `looks_like_pk_column` |
| `keyword_hit` (0/1) | existing PK keyword check |
| `has_time_dimension` (0/1) | existing regex/keyword check |
| `row_count`, `col_count` | table shape |

```python
import numpy as np
from sklearn.linear_model import LogisticRegression
from sentence_transformers import SentenceTransformer

encoder = SentenceTransformer('all-MiniLM-L6-v2')  # already loaded for the dictionary

def build_features(table_title, headers, numeric_density, pk_cardinality_ratio,
                    has_time_dimension, row_count, col_count, keyword_hit):
    text = f"{table_title} {' '.join(headers)}"
    embedding = encoder.encode(text)  # 384-dim
    structural = np.array([
        numeric_density, pk_cardinality_ratio, float(has_time_dimension),
        row_count, col_count, float(keyword_hit)
    ])
    return np.concatenate([embedding, structural])

# X: list of feature vectors from labeled rows, y: 'metric_facts' / 'reference_data'
head = LogisticRegression(max_iter=1000, class_weight='balanced')
head.fit(X, y)

def route_table_encoder(features, confidence_floor=0.70):
    proba = head.predict_proba([features])[0]
    best_idx = np.argmax(proba)
    if proba[best_idx] < confidence_floor:
        return "needs_slm_tiebreak"
    return head.classes_[best_idx]
```

At a few hundred labeled examples, a well-chosen 20–100M encoder + head can
plausibly beat a fine-tuned 1–2B decoder on both accuracy and stability, at a
fraction of the training/inference cost — but that's the hypothesis this
trial is meant to check, not an assumption baked into the design.

**Candidate B — SLM zero-shot.** No training needed, and it can reason
about arbitrary/novel captions in a way a small trained head might not
generalize to, since table forms vary per document rather than following a
fixed set of layouts.

```python
TIEBREAK_PROMPT = """Analyze this table title: '{table_title}'.
Headers: {headers}
Is the primary purpose of this table to show aggregated financial/statistical
metrics over time, or is it a transaction log/list of individual entity
records?
Reply with ONLY one word: 'facts' or 'reference'."""

def route_table_slm(table_title, headers, llm_client):
    prompt = TIEBREAK_PROMPT.format(table_title=table_title, headers=headers)
    response = llm_client.generate(prompt, max_tokens=5).strip().lower()
    return "metric_facts" if response == "facts" else "reference_data"
```

### 7.1 Evaluation Protocol

Run both candidates against the same held-out labeled rows. Score
**precision/recall per class** (not just overall accuracy — a router that's
great at `reference_data` but weak at `metric_facts` will quietly starve your
charting pipeline).

Additionally, track **routing flip rate** across retrains: if the encoder head
reclassifies 15% of previously-routed tables on each retrain, that's a
stability problem even if aggregate precision goes up. Measure this as:

```
flip_rate = |tables reclassified by new model| / |total tables|
```

A healthy flip rate after a retrain should trend toward zero as the labeled set
grows. If it doesn't, the feature set is underspecified or the training set has
label noise.

Whichever candidate wins deploys as primary; the other can still serve as the
low-confidence fallback (Stage 2A already routes low-confidence encoder
predictions to the SLM prompt either way).

**Escalation path if the frozen-encoder head underperforms:** unfreeze the
last 1–2 layers of MiniLM, or swap to CamemBERT-base (110M, French-native)
and fine-tune end-to-end on the same labeled set — still an order of
magnitude smaller than any decoder-based option.

**Bootstrap and retrain loop:** identical pattern to Section 6's dictionary
consolidation — Section 5's cascade pre-labels, you correct, corrections
accumulate into a training/eval set, retrain the encoder head periodically
(cheap enough to do on every batch of ~50 new corrections). The SLM prompt
needs no retraining but should be re-evaluated against the same growing set
to catch drift.

---

## 8. Routing Correction and Re-ingestion

If a table was incorrectly routed (e.g. a metric table landed in
`reference_data`), the correction workflow is:

1. **Flag the row** in the source table with a correction annotation (e.g. via
   the review queue or a manual label in the labeled set).
2. **Re-ingest the source PDF** (or the specific table, if the ingestion
   pipeline supports table-level re-runs). The `route_source` and
   `route_confidence` columns on both `metric_facts` and `reference_data`
   identify which router version made the original decision.
3. **Delete the mis-routed row** from the wrong table. The `document_id`,
   `page_number`, and `table_index` columns provide enough provenance to
   identify and remove the incorrect record without a full document re-ingest
   in simple cases.

For bulk corrections after a router retrain:

```python
def re_route_document(document_id: int, router_fn, db_conn):
    """
    Re-runs routing for all tables in a document.
    Moves rows between metric_facts and reference_data as needed.
    """
    # 1. Fetch all tables for the document (from raw extraction cache)
    # 2. Re-run router_fn on each table
    # 3. Compare new route vs. existing route
    # 4. For mismatches: delete from old table, insert into new table
    # 5. Log all moves for audit trail
    pass  # Implementation depends on extraction cache format
```

The key design decision: **raw extraction results are cached** (either as files
or in a staging table) so that re-routing does not require re-running OCR or
SLM boundary queries. Only the routing decision and downstream insert change.

---

*End of memo v5. Changes vs. v4: added `unit_scale_override` column on
`metric_facts` for mixed-scale filings (Section 4.2), surfaced
`MATCH_THRESHOLD` as a named constant and MLflow param (Section 5), added
`reporting_date` enforcement via application-layer validator with
`resolve_reporting_date()` (Section 4.1), added SLM boundary fallback
heuristic with `parse_boundary_response()` (Section 2.1), added unified
`review_queue` SQL view (Section 6.1), added routing flip rate metric to
evaluation protocol (Section 7.1), added `route_source` / `route_confidence`
provenance columns to both fact tables, and added correction/re-ingestion
workflow (Section 8). Changes vs. v3: reframed Section 7 from a settled
decision into a head-to-head trial — added the SLM zero-shot candidate
(prompt + parsing code) alongside the encoder classifier, added an evaluation
plan (per-class precision/recall on a held-out labeled set, not just overall
accuracy), and updated Section 3's diagrams to show both candidates as
parallel stages after the bootstrap rule cascade rather than the classifier
as the default winner. Changes vs. v2: added Section 7 — encoder classifier
with feature schema, starter code, and the bootstrap/retrain loop reusing the
rule cascade as a weak labeler. Changes vs. v1: fixed routing-script bugs
(period-keyword loop, French number density), added cardinality check to
primary-key detection, moved `metric_type` onto the dictionary, added
`documents` table for currency/unit-scale normalization, added provenance
columns (`page_number`, `table_index`) to both fact tables, added trigram
pre-filter alongside vector search, added confidence/review tracking and a
periodic consolidation query, and documented the full period→date mapping.*
