"""Surya2 script — exercise layout, recognition, table_rec via the
inference manager. Detection + OCR-error stay in their own torch paths.

Refactored from Streamlit GUI into a plain main() you call directly:
    main("full_page_ocr", "path/to/file.pdf", pages=range(1, 11))

Supports page ranges for PDFs — all pages are rendered then batched
through Surya's internal ThreadPoolExecutor for parallel inference.
"""

from __future__ import annotations

import io
import json
import os
import time
from pathlib import Path
from typing import List, Optional, Sequence, Union

# ── CRITICAL: Set env vars BEFORE importing surya ────────────────────────────
# pydantic_settings reads os.environ at import time when Settings() is created.
# If we don't set these before `from surya...`, Surya auto-detects an NVIDIA GPU
# and picks the "vllm" (Docker) backend instead of "llamacpp".
os.environ.setdefault("SURYA_INFERENCE_BACKEND", "llamacpp")
os.environ.setdefault("LLAMA_CPP_BINARY", r"C:\dev\llama-cpp\llama-server.exe")
os.environ.setdefault("SURYA_INFERENCE_PARALLEL", "1")
os.environ.setdefault("SURYA_INFERENCE_CTX_PER_SLOT", "8192")  # default 12288, reduce if OOM

import pypdfium2
from PIL import Image, ImageDraw

from surya.debug.draw import draw_polys_on_image, draw_bboxes_on_image
from surya.detection import TextDetectionResult
from surya.inference import SuryaInferenceManager
from surya.layout import LayoutPredictor
from surya.layout.schema import LayoutResult
from surya.recognition import RecognitionPredictor
from surya.recognition.schema import PageOCRResult
from surya.settings import settings
from surya.table_rec import TableRecPredictor
from surya.table_rec.schema import TableResult


# ── Environment setup (must be called before any surya model init) ───────────

def setup_env(
    backend: str = "llamacpp",
    llama_binary: str = r"C:\dev\llama-cpp\llama-server.exe",
    parallel: int = 1,
    extra_path: str = r"C:\dev\llama-cpp",
    # local_model: str = r"D:\llamacpp\models\qwen2-vl-2b.gguf",
    # local_mmproj: str = r"D:\llamacpp\models\qwen2-vl-mmproj.gguf",
    text_threshold: float = 0.6,
    blank_threshold: float = 0.35,
    highres_dpi: int = 200,
):
    """Set environment variables for surya inference before loading models.

    Call this BEFORE main() if you need GPU / llamacpp config or local models.
    """
    os.environ["SURYA_INFERENCE_BACKEND"] = backend
    os.environ["LLAMA_CPP_BINARY"] = llama_binary
    os.environ["SURYA_INFERENCE_PARALLEL"] = str(parallel)
    
    # Fix: We must update the Pydantic settings object directly. Setting os.environ
    # here does nothing because the settings module was already imported at the top of the file!
    from surya.settings import settings
    settings.DETECTOR_TEXT_THRESHOLD = text_threshold
    settings.DETECTOR_BLANK_THRESHOLD = blank_threshold
    settings.IMAGE_DPI_HIGHRES = highres_dpi
    
    # Uncomment below to override Surya's model with your local Qwen weights:
    # if local_model:
    #     os.environ["SURYA_GGUF_LOCAL_MODEL_PATH"] = local_model
    # if local_mmproj:
    #     os.environ["SURYA_GGUF_LOCAL_MMPROJ_PATH"] = local_mmproj
        
    if extra_path:
        os.environ["PATH"] = extra_path + ";" + os.environ.get("PATH", "")
    print(f"ENV: backend={backend}, parallel={parallel}, binary={llama_binary}")
    print(f"ENV: text_threshold={text_threshold}, blank_threshold={blank_threshold}, dpi={highres_dpi}")




# ── Globals (loaded once) ────────────────────────────────────────────────────
_predictors = None
_fast_layout = None


def _load_predictors():
    global _predictors
    if _predictors is not None:
        return _predictors
    print("Loading predictors …")
    manager = SuryaInferenceManager()
    layout_predictor = LayoutPredictor(manager)
    rec_predictor = RecognitionPredictor(manager)
    table_rec_predictor = TableRecPredictor(manager)

    from surya.detection import DetectionPredictor
    from surya.ocr_error import OCRErrorPredictor

    _predictors = {
        "manager": manager,
        "layout": layout_predictor,
        "recognition": rec_predictor,
        "table_rec": table_rec_predictor,
        "detection": DetectionPredictor(),
        "ocr_error": OCRErrorPredictor(),
    }
    print("Predictors loaded ✓")
    return _predictors


def _load_fast_layout():
    global _fast_layout
    if _fast_layout is not None:
        return _fast_layout
    from surya.fast_layout import FastLayoutPredictor
    _fast_layout = FastLayoutPredictor()
    return _fast_layout


def _get_layout_predictor(use_fast: bool):
    predictors = _load_predictors()
    return _load_fast_layout() if use_fast else predictors["layout"]


# ── HTML assembly ────────────────────────────────────────────────────────────

def _assemble_page_html(page: PageOCRResult) -> str:
    """Reconstruct a div-block whole-page HTML from a PageOCRResult."""
    parts: List[str] = []
    for blk in page.blocks:
        if blk.skipped:
            continue
        x0, y0, x1, y1 = (int(c) for c in blk.bbox)
        body = blk.html or ""
        parts.append(
            f'<div data-bbox="{x0} {y0} {x1} {y1}" data-label="{blk.label}">{body}</div>'
        )
    return "\n".join(parts)


def _print_timing(label: str, elapsed_s: float, extra: str = "") -> None:
    detail = f" — {extra}" if extra else ""
    print(f"⏱ {label}: {elapsed_s * 1000:.0f} ms ({elapsed_s:.2f}s){detail}")


# ── Image / PDF loading ─────────────────────────────────────────────────────

def open_pdf(pdf_path: str):
    with open(pdf_path, "rb") as f:
        data = f.read()
    return pypdfium2.PdfDocument(io.BytesIO(data))


def get_page_image(pdf_path: str, page_num: int, dpi: int = settings.IMAGE_DPI) -> Image.Image:
    doc = open_pdf(pdf_path)
    page = doc[page_num - 1]
    bitmap = page.render(scale=dpi / 72)
    pil_image = bitmap.to_pil()
    doc.close()
    return pil_image


def page_counter(pdf_path: str) -> int:
    doc = open_pdf(pdf_path)
    count = len(doc)
    doc.close()
    return count


def load_input_image(file_path: str, page_num: int = 1) -> Image.Image:
    """Load image from a file path (PDF or image)."""
    ext = Path(file_path).suffix.lower()
    if ext == ".pdf":
        return get_page_image(file_path, page_num, settings.IMAGE_DPI_HIGHRES)
    else:
        return Image.open(file_path).convert("RGB")


def _load_page_range(file_path: str, pages: Sequence[int]) -> List[Image.Image]:
    """Render multiple PDF pages sequentially from a single document handle.

    pypdfium2 wraps native PDFium C code which is NOT thread-safe —
    concurrent PdfDocument access crashes. Sequential rendering from one
    handle is fast (native C render) and avoids the issue.
    """
    ext = Path(file_path).suffix.lower()
    if ext != ".pdf":
        # For images, just load once
        return [Image.open(file_path).convert("RGB")]

    print(f"Rendering {len(pages)} page(s) …")
    t = time.perf_counter()

    doc = open_pdf(file_path)
    dpi = settings.IMAGE_DPI_HIGHRES
    images = []
    for pg in pages:
        page = doc[pg - 1]
        bitmap = page.render(scale=dpi / 72)
        images.append(bitmap.to_pil())
    doc.close()

    elapsed = time.perf_counter() - t
    _print_timing("Page rendering", elapsed, f"{len(pages)} pages")
    return images


# ── Core analysis functions (multi-page aware) ──────────────────────────────

def text_detection_batch(images: List[Image.Image]) -> List[tuple[Image.Image, TextDetectionResult, float]]:
    """Run text detection on a list of images."""
    predictors = _load_predictors()
    results = []
    for img in images:
        t = time.perf_counter()
        text_pred = predictors["detection"]([img])[0]
        elapsed = time.perf_counter() - t
        text_polygons = [p.polygon for p in text_pred.bboxes]
        det_img = draw_polys_on_image(text_polygons, img.copy())
        results.append((det_img, text_pred, elapsed))
    return results


def layout_detection_batch(
    images: List[Image.Image], use_fast: bool = False
) -> List[tuple[Image.Image, LayoutResult, float]]:
    """Run layout detection on a list of images. Surya batches internally."""
    pred_fn = _get_layout_predictor(use_fast)
    t = time.perf_counter()
    preds = pred_fn(images)
    total_elapsed = time.perf_counter() - t

    results = []
    per_page = total_elapsed / len(images) if images else 0
    for img, pred in zip(images, preds):
        polygons = [p.polygon for p in pred.bboxes]
        labels = [
            f"{p.label}-{p.position}-c{p.count}-{round(p.confidence or 0, 2)}"
            for p in pred.bboxes
        ]
        annotated = draw_polys_on_image(
            polygons, img.copy(), labels=labels, label_font_size=14
        )
        results.append((annotated, pred, per_page))
    return results


def block_ocr_batch(
    images: List[Image.Image],
) -> List[tuple[Image.Image, PageOCRResult, LayoutResult, float, float]]:
    """Layout → block OCR on multiple pages. Surya batches all blocks across
    all pages into one parallel inference call."""
    predictors = _load_predictors()

    # 1. Layout for all pages at once
    t_layout = time.perf_counter()
    layouts = predictors["layout"](images)
    layout_elapsed = time.perf_counter() - t_layout

    # 2. Recognition for all pages + layouts at once (batched internally)
    t_blocks = time.perf_counter()
    page_results = predictors["recognition"](images, layouts)
    blocks_elapsed = time.perf_counter() - t_blocks

    results = []
    for img, page, layout in zip(images, page_results, layouts):
        annotated = img.copy()
        draw = ImageDraw.Draw(annotated)
        for blk in page.blocks:
            x0, y0, x1, y1 = blk.bbox
            color = "red" if blk.error else ("orange" if blk.skipped else "green")
            draw.rectangle((x0, y0, x1, y1), outline=color, width=3)
            draw.text((x0 + 4, y0 + 4), f"{blk.reading_order} {blk.label}", fill=color)
        results.append((annotated, page, layout, layout_elapsed / len(images), blocks_elapsed / len(images)))
    return results


def full_page_ocr_batch(images: List[Image.Image]) -> List[tuple[Image.Image, PageOCRResult, float]]:
    """Full-page OCR on multiple images. All pages are sent to Surya in one
    batch — Surya's ThreadPoolExecutor processes them in parallel through
    the llama-server's slots (controlled by SURYA_INFERENCE_PARALLEL)."""
    predictors = _load_predictors()

    t = time.perf_counter()
    page_results = predictors["recognition"](images, full_page=True)
    total_elapsed = time.perf_counter() - t

    results = []
    per_page = total_elapsed / len(images) if images else 0
    for img, page in zip(images, page_results):
        annotated = img.copy()
        draw = ImageDraw.Draw(annotated)
        for blk in page.blocks:
            x0, y0, x1, y1 = blk.bbox
            color = "red" if blk.error else ("orange" if blk.skipped else "green")
            draw.rectangle((x0, y0, x1, y1), outline=color, width=3)
            draw.text((x0 + 4, y0 + 4), f"{blk.reading_order} {blk.label}", fill=color)
        results.append((annotated, page, per_page))
    return results


def table_recognition_batch(
    images: List[Image.Image],
    mode: str,
    skip_table_detection: bool,
    use_fast_layout: bool = False,
) -> List[tuple[Image.Image, List[TableResult], float, float]]:
    """Table recognition on multiple images."""
    predictors = _load_predictors()
    results = []
    for img in images:
        layout_elapsed = 0.0
        if skip_table_detection:
            table_imgs = [img]
            table_bboxes = [(0, 0, img.size[0], img.size[1])]
        else:
            t = time.perf_counter()
            layout = _get_layout_predictor(use_fast_layout)([img])[0]
            layout_elapsed = time.perf_counter() - t
            tables = [b for b in layout.bboxes if b.label in ("Table", "TableOfContents")]
            if not tables:
                results.append((img.copy(), [], layout_elapsed, 0.0))
                continue
            table_bboxes = [tuple(int(c) for c in b.bbox) for b in tables]
            table_imgs = [img.crop(b) for b in table_bboxes]

        t = time.perf_counter()
        if mode == "full":
            table_preds = predictors["table_rec"].predict_full(table_imgs)
        else:
            table_preds = predictors["table_rec"].predict_simple(table_imgs)
        table_rec_elapsed = time.perf_counter() - t

        out_img = img.copy()
        for pred, table_img, tbbox in zip(table_preds, table_imgs, table_bboxes):
            if pred.error or pred.mode != "simple" or not pred.rows:
                continue
            row_bboxes = [r.bbox for r in pred.rows]
            col_bboxes = [c.bbox for c in pred.cols]
            row_labels = [r.label for r in pred.rows]
            col_labels = [c.label for c in pred.cols]
            annot = table_img.copy()
            annot = draw_bboxes_on_image(
                row_bboxes, annot, labels=row_labels, label_font_size=14, color="blue"
            )
            annot = draw_bboxes_on_image(
                col_bboxes, annot, labels=col_labels, label_font_size=14, color="red"
            )
            out_img.paste(annot, (tbbox[0], tbbox[1]))
        results.append((out_img, table_preds, layout_elapsed, table_rec_elapsed))
    return results


def ocr_errors(pdf_path: str, page_count: int, sample_len=512, max_samples=10, max_pages=15):
    predictors = _load_predictors()
    from pdftext.extraction import plain_text_output

    page_middle = page_count // 2
    page_range = range(
        max(page_middle - max_pages, 0), min(page_middle + max_pages, page_count)
    )
    text = plain_text_output(pdf_path, page_range=page_range)

    sample_gap = len(text) // max_samples
    if len(text) == 0 or sample_gap == 0:
        return "This PDF has no text or very little text", ["no text"]

    if sample_gap < sample_len:
        sample_gap = sample_len

    samples = []
    for i in range(0, len(text), sample_gap):
        samples.append(text[i : i + sample_len])

    results = predictors["ocr_error"](samples)
    label = "This PDF has good text."
    if results.labels.count("bad") / len(results.labels) > 0.2:
        label = "This PDF may have garbled or bad OCR text."
    return label, results.labels


# ── Per-page output saver (JSON only) ────────────────────────────────────────

def _save_page_results(
    action: str,
    page_num: int,
    output_dir: str,
    page: Optional[PageOCRResult] = None,
    text_pred: Optional[TextDetectionResult] = None,
    layout_pred: Optional[LayoutResult] = None,
    table_preds: Optional[List[TableResult]] = None,
):
    """Save JSON results for a single page into output_dir/page_NNN/."""
    os.makedirs(output_dir, exist_ok=True)

    if text_pred is not None:
        json_path = os.path.join(output_dir, "text_detection.json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(text_pred.model_dump(exclude=["heatmap", "affinity_map"]),
                    f, indent=2, default=str)

    if layout_pred is not None:
        json_path = os.path.join(output_dir, "layout.json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(layout_pred.model_dump(), f, indent=2, default=str)

    if page is not None:
        blocks_data = []
        for blk in page.blocks:
            blocks_data.append({
                "reading_order": blk.reading_order,
                "label": blk.label,
                "confidence": blk.confidence,
                "bbox": blk.bbox,
                "skipped": blk.skipped,
                "error": blk.error,
                "html": blk.html if not blk.skipped and not blk.error else None,
            })
        with open(os.path.join(output_dir, f"{action}.json"), "w", encoding="utf-8") as f:
            json.dump(blocks_data, f, indent=2, default=str)

    if table_preds is not None:
        for i, pred in enumerate(table_preds):
            if pred.mode == "full" and pred.html:
                with open(os.path.join(output_dir, f"table_{i}.html"), "w", encoding="utf-8") as f:
                    f.write(pred.html)
            else:
                with open(os.path.join(output_dir, f"table_{i}.json"), "w", encoding="utf-8") as f:
                    json.dump(pred.model_dump(), f, indent=2, default=str)


def _save_combined_html(
    action: str,
    page_results: List[PageOCRResult],
    page_list: List[int],
    output_dir: str,
) -> None:
    """Write a single HTML file combining all page results."""
    parts: List[str] = [
        '<!DOCTYPE html>',
        '<html lang="en">',
        '<head>',
        '  <meta charset="utf-8">',
        f'  <title>{action} \u2014 all pages</title>',
        '  <style>',
        '    .page { page-break-after: always; border-bottom: 2px dashed #ccc;',
        '            margin-bottom: 2em; padding-bottom: 1em; }',
        '    .page-header { font-family: sans-serif; color: #555;',
        '                   margin-bottom: 0.5em; font-size: 1.2em; }',
        '  </style>',
        '</head>',
        '<body>',
    ]
    for page_ocr, pg in zip(page_results, page_list):
        page_html = _assemble_page_html(page_ocr)
        parts.append(f'<div class="page" data-page="{pg}">')
        parts.append(f'  <div class="page-header">Page {pg}</div>')
        parts.append(f'  {page_html}')
        parts.append('</div>')
    parts.append('</body>')
    parts.append('</html>')

    html_path = os.path.join(output_dir, f"{action}.html")
    with open(html_path, "w", encoding="utf-8") as f:
        f.write("\n".join(parts))
    print(f"Saved combined HTML \u2192 {html_path}")


# ── Main entry point ─────────────────────────────────────────────────────────

VALID_ACTIONS = [
    "full_page_ocr",
    "text_detection",
    "layout",
    "block_ocr",
    "table_rec",
    "ocr_errors",
]


def exec_surya(
    action: str,
    file_path: str,
    pages: Union[int, Sequence[int], range, None] = None,
    output_dir: str = r"C:\Users\Mohamed\Desktop\Stage value\finantial_bi_analyst\data\artifacts\01_ocr",
    use_fast_layout: bool = True,
    table_mode: str = "full",
    skip_table_detection: bool = False,
):
    """Run a Surya2 analysis action on a file and save results.

    Parameters
    ----------
    action : str
        One of: full_page_ocr, text_detection, layout, block_ocr,
                table_rec, ocr_errors
    file_path : str
        Path to a PDF or image file.
    pages : int | list[int] | range | None
        Which pages to process (1-based).
        - int: single page (e.g. 3)
        - list/range: multiple pages (e.g. range(1, 11) or [1,3,5])
        - None: all pages (PDF) or the single image
    output_dir : str
        Directory where output images / HTML / JSON are saved.
        Multi-page runs create page_NNN/ subdirectories.
    use_fast_layout : bool
        Use the fast layout detector (default True).
    table_mode : str
        "simple" (rows+cols) or "full" (full HTML).
    skip_table_detection : bool
        Treat entire page as a single table (for table_rec).
    """
    if action not in VALID_ACTIONS:
        raise ValueError(
            f"Unknown action '{action}'. Choose from: {', '.join(VALID_ACTIONS)}"
        )

    os.makedirs(output_dir, exist_ok=True)
    file_path = str(Path(file_path).resolve())
    ext = Path(file_path).suffix.lower()
    is_pdf = ext == ".pdf"

    # ── Resolve page list ──
    if is_pdf:
        total_pages = page_counter(file_path)
        if pages is None:
            page_list = list(range(1, total_pages + 1))
        elif isinstance(pages, int):
            page_list = [pages]
        else:
            page_list = list(pages)
        # Clamp to valid range
        page_list = [p for p in page_list if 1 <= p <= total_pages]
        if not page_list:
            print("ERROR: no valid pages in the given range.")
            return
    else:
        page_list = [1]  # images have a single "page"

    print(f"Action     : {action}")
    print(f"File       : {file_path}")
    print(f"Pages      : {page_list[0]}–{page_list[-1]} ({len(page_list)} pages)" if len(page_list) > 1 else f"Page       : {page_list[0]}")
    print(f"Output dir : {output_dir}")
    print()

    # ── ocr_errors (PDF-only, no images needed) ──
    if action == "ocr_errors":
        if not is_pdf:
            print("ERROR: ocr_errors only works with PDF files.")
            return
        label, results = ocr_errors(file_path, total_pages)
        print(label)
        results_path = os.path.join(output_dir, "ocr_errors.json")
        with open(results_path, "w", encoding="utf-8") as f:
            json.dump({"label": label, "sample_labels": results}, f, indent=2)
        print(f"Saved → {results_path}")
        return

    # ── Load all page images ──
    images = _load_page_range(file_path, page_list)
    print(f"Loaded {len(images)} image(s), size={images[0].size}\n")

    t_total = time.perf_counter()

    # ── Dispatch (all batch-aware) ──
    if action == "text_detection":
        batch_results = text_detection_batch(images)
        for (det_img, text_pred, elapsed), pg in zip(batch_results, page_list):
            _print_timing(f"Page {pg} text detection", elapsed, f"{len(text_pred.bboxes)} polys")
            _save_page_results(action, pg, output_dir, text_pred=text_pred)

    elif action == "layout":
        batch_results = layout_detection_batch(images, use_fast=use_fast_layout)
        tag = "Layout (fast)" if use_fast_layout else "Layout"
        total_blocks = sum(len(pred.bboxes) for _, pred, _ in batch_results)
        _print_timing(f"{tag} \u2014 all {len(images)} pages", batch_results[0][2] * len(images), f"{total_blocks} blocks total")
        for (annotated, pred, elapsed), pg in zip(batch_results, page_list):
            _save_page_results(action, pg, output_dir, layout_pred=pred)

    elif action == "block_ocr":
        batch_results = block_ocr_batch(images)
        all_pages = []
        for (annotated, page, layout, t_l, t_b), pg in zip(batch_results, page_list):
            n_blocks = len(page.blocks)
            n_ok = sum(1 for b in page.blocks if not b.skipped and not b.error)
            print(f"  Page {pg}: {n_blocks} blocks, {n_ok} OCR'd")
            _save_page_results(action, pg, output_dir, page=page)
            all_pages.append(page)
        _save_combined_html(action, all_pages, page_list, output_dir)

    elif action == "full_page_ocr":
        batch_results = full_page_ocr_batch(images)
        all_pages = []
        for (annotated, page, elapsed), pg in zip(batch_results, page_list):
            n_blocks = len(page.blocks)
            n_ok = sum(1 for b in page.blocks if not b.skipped and not b.error)
            print(f"  Page {pg}: {n_blocks} blocks, {n_ok} OK")
            _save_page_results(action, pg, output_dir, page=page)
            all_pages.append(page)
        _save_combined_html(action, all_pages, page_list, output_dir)

    elif action == "table_rec":
        batch_results = table_recognition_batch(
            images, table_mode, skip_table_detection, use_fast_layout=use_fast_layout
        )
        for (table_img, preds, t_l, t_t), pg in zip(batch_results, page_list):
            print(f"  Page {pg}: {len(preds)} table(s)")
            _save_page_results(action, pg, output_dir, table_preds=preds)

    total_elapsed = time.perf_counter() - t_total
    _print_timing("Total", total_elapsed, f"{len(images)} page(s)")
    print("\nDone ✓")


# ── Call it directly here ────────────────────────────────────────────────────

if __name__ == "__main__":
    # Set env BEFORE loading models
    setup_env(
        backend="llamacpp",
        llama_binary=r"C:\dev\llama-cpp\llama-server.exe",
        parallel=2,
        # Image Resolution (Controls scaling before passing to model)
        # Default: 250. If image is blurry, try 300. If image > 2048px width, try 200 or 150.
        highres_dpi=200,
    )

    exec_surya(
        action="full_page_ocr",
        file_path=r"C:\Users\Mohamed\Desktop\model_playground\data\raw\raw_text.pdf",
        pages=range(1,16),   # ← pages 1 through 5 (use int for single, None for all)
        output_dir=r"C:\Users\Mohamed\Desktop\model_playground\data\artefacts\ocr_output\surya_v2t",
        use_fast_layout=True,
        table_mode="full",
        skip_table_detection=False,
    )
