from transformers import TableTransformerForObjectDetection, DetrImageProcessor
import torch
from PIL import Image
import matplotlib.pyplot as plt

# 1. Load the model and processor
model_name = "microsoft/table-transformer-structure-recognition"
processor = DetrImageProcessor.from_pretrained(model_name)
model = TableTransformerForObjectDetection.from_pretrained(model_name)


# 2. Load your image (Note: This model works best on a CROPPED image of a table)
image_path = r"C:\Users\Mohamed\Pictures\Screenshots\Screenshot 2026-07-31 145922.png"
image = Image.open(image_path).convert("RGB")

# 3. Prepare the image and run inference
inputs = processor(images=image, return_tensors="pt")
outputs = model(**inputs)

# 4. Post-process the results (thresholding at 0.7 confidence)
target_sizes = torch.tensor([image.size[::-1]])
results = processor.post_process_object_detection(outputs, threshold=0.7, target_sizes=target_sizes)[0]

import matplotlib.patches as patches
import matplotlib.cm as cm

# 5. Visualize the Output
plt.figure(figsize=(20, 14), dpi=150) # Increased size and resolution
plt.imshow(image)
ax = plt.gca()

# Create a colormap for the different classes
colors = plt.get_cmap('tab10')
legend_patches = {}

for score, label, box in zip(results["scores"], results["labels"], results["boxes"]):
    label_item = label.item()
    label_name = model.config.id2label[label_item]
    color = colors(label_item % 10)
    
    box = [round(i, 2) for i in box.tolist()]
    x_min, y_min, x_max, y_max = box[0], box[1], box[2], box[3]
    
    # Draw Bounding Box with thinner lines to reduce overlap visual clutter
    rect = patches.Rectangle((x_min, y_min), x_max - x_min, y_max - y_min, 
                             fill=False, color=color, linewidth=1.5, alpha=0.9)
    ax.add_patch(rect)
    
    # Store unique patches for the legend
    if label_name not in legend_patches:
        legend_patches[label_name] = patches.Patch(color=color, label=label_name)

    # Use a much smaller font, only show the score, and make the background semi-transparent
    label_text = f"{round(score.item(), 2)}"
    ax.text(x_min, y_min, label_text, fontsize=7, color='black', 
            bbox=dict(facecolor=color, alpha=0.5, edgecolor='none', pad=0.5),
            verticalalignment='top')

# Show legend cleanly on the right side, outside the main image
plt.legend(handles=list(legend_patches.values()), loc='upper left', bbox_to_anchor=(1.01, 1), fontsize=12)
plt.axis('off')
plt.tight_layout()
plt.show()

# 6. Advanced OCR Extraction
from rapidocr_onnxruntime import RapidOCR
import cv2
import numpy as np

def box_iom(box1, box2):
    """Calculate Intersection over Minimum Area (IoM).
    This is better than IoU for tables because it handles overlapping 
    columns gracefully regardless of their absolute size.
    """
    x_left = max(box1[0], box2[0])
    y_top = max(box1[1], box2[1])
    x_right = min(box1[2], box2[2])
    y_bottom = min(box1[3], box2[3])
    
    if x_right <= x_left or y_bottom <= y_top:
        return 0.0
    
    inter = (x_right - x_left) * (y_bottom - y_top)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    
    min_area = min(area1, area2)
    return inter / min_area if min_area > 0 else 0.0

def nms_boxes_dynamic(boxes_with_scores, axis='both'):
    """
    Dynamic Non-Maximum Suppression.
    Calculates the threshold dynamically based on the median size of the boxes.
    """
    if not boxes_with_scores:
        return []
    
    # 1. Calculate dynamic threshold based on median box sizes
    widths = [b[2] - b[0] for b, s in boxes_with_scores]
    heights = [b[3] - b[1] for b, s in boxes_with_scores]
    med_w = np.median(widths) if widths else 1
    med_h = np.median(heights) if heights else 1
    
    # Heuristic: If we are processing columns and they are very thin,
    # we need a HIGHER threshold (less forgiving/less aggressive merging) 
    # so we don't accidentally delete valid adjacent columns.
    # Base threshold is 0.4, but scales up to 0.85 for very dense tables.
    if axis == 'col':
        dynamic_thresh = min(0.85, max(0.4, 50.0 / med_w)) 
    elif axis == 'row':
        dynamic_thresh = min(0.85, max(0.4, 20.0 / med_h))
    else:
        dynamic_thresh = 0.5
        
    # Sort by score descending
    sorted_items = sorted(boxes_with_scores, key=lambda x: x[1], reverse=True)
    kept = []
    
    while sorted_items:
        best = sorted_items.pop(0)
        kept.append(best[0])
        
        remaining = []
        for item in sorted_items:
            # Use IoM (Intersection over Minimum) instead of standard IoU
            if box_iom(best[0], item[0]) < dynamic_thresh:
                remaining.append(item)
        sorted_items = remaining
        
    return kept

def extract_table_advanced(image, results, model):
    rows_raw = []
    cols_raw = []
    spanning_cells_raw = []
    
    # Step 1: Parse and collect boxes with scores
    for score, label, box in zip(results["scores"], results["labels"], results["boxes"]):
        label_name = model.config.id2label[label.item()]
        b = box.tolist()
        s = score.item()
        if label_name == "table row":
            rows_raw.append((b, s))
        elif label_name == "table column":
            cols_raw.append((b, s))
        elif label_name == "table spanning cell":
            spanning_cells_raw.append((b, s))
    
    # Step 2: Apply NMS to rows and columns separately
    rows = nms_boxes_dynamic(rows_raw, axis='row')
    cols = nms_boxes_dynamic(cols_raw, axis='col')
    spanning_cells = nms_boxes_dynamic(spanning_cells_raw, axis='both')
    
    rows = sorted(rows, key=lambda x: x[1])  # sort top-to-bottom
    cols = sorted(cols, key=lambda x: x[0])  # sort left-to-right
    
    if not rows or not cols:
        return "<p>No table structure detected.</p>"
    
    print(f"After NMS: {len(rows)} rows, {len(cols)} columns, {len(spanning_cells)} spanning cells.")
    
    # Step 3: Build a Master Grid from sorted Y/X midpoints
    # Instead of relying on raw box edges, we use the midpoints of each
    # row/col box to define the grid lines, then extend to edges.
    
    # Collect all Y boundaries from rows
    row_bounds = []
    for i, r in enumerate(rows):
        y_min = r[1]
        y_max = r[3]
        row_bounds.append((y_min, y_max))
    
    # Collect all X boundaries from columns
    col_bounds = []
    for i, c in enumerate(cols):
        x_min = c[0]
        x_max = c[2]
        col_bounds.append((x_min, x_max))
    
    n_rows = len(row_bounds)
    n_cols = len(col_bounds)
    
    # Step 4: Initialize RapidOCR and run once on the full image
    engine = RapidOCR()
    img_np = np.array(image)
    if img_np.ndim == 3 and img_np.shape[2] == 3:
        img_cv2 = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
    else:
        img_cv2 = img_np
    
    ocr_result, _ = engine(img_cv2)
    
    words = []
    if ocr_result is not None:
        for res in ocr_result:
            pts = res[0]
            text = res[1]
            x_coords = [p[0] for p in pts]
            y_coords = [p[1] for p in pts]
            words.append({
                'text': text,
                'box': [min(x_coords), min(y_coords), max(x_coords), max(y_coords)]
            })
    
    # Step 5: Build grid and resolve spanning cells
    grid = [[{'text': [], 'colspan': 1, 'rowspan': 1, 'covered': False}
             for _ in range(n_cols)] for _ in range(n_rows)]
    
    def row_overlap(span_box, row_box):
        """Check if a span box overlaps a row (Y-axis) by > 50% of the row's height."""
        y_top = max(span_box[1], row_box[1])
        y_bot = min(span_box[3], row_box[3])
        if y_bot <= y_top:
            return False
        overlap = y_bot - y_top
        row_h = row_box[3] - row_box[1]
        return (overlap / row_h) > 0.5 if row_h > 0 else False
    
    def col_overlap(span_box, col_box):
        """Check if a span box overlaps a column (X-axis) by > 50% of the column's width."""
        x_left = max(span_box[0], col_box[0])
        x_right = min(span_box[2], col_box[2])
        if x_right <= x_left:
            return False
        overlap = x_right - x_left
        col_w = col_box[2] - col_box[0]
        return (overlap / col_w) > 0.5 if col_w > 0 else False
    
    # Sort spanning cells largest-first so big spans take priority
    spanning_cells_sorted = sorted(spanning_cells, 
                                    key=lambda s: (s[2]-s[0])*(s[3]-s[1]), reverse=True)
    
    for span in spanning_cells_sorted:
        span_r_idxs = [i for i, r in enumerate(rows) if row_overlap(span, r)]
        span_c_idxs = [i for i, c in enumerate(cols) if col_overlap(span, c)]
        
        if not span_r_idxs or not span_c_idxs:
            continue
        
        start_r, end_r = min(span_r_idxs), max(span_r_idxs)
        start_c, end_c = min(span_c_idxs), max(span_c_idxs)
        rowspan = end_r - start_r + 1
        colspan = end_c - start_c + 1
        
        if rowspan > 1 or colspan > 1:
            # Only apply if the anchor cell isn't already covered by a bigger span
            if not grid[start_r][start_c]['covered']:
                grid[start_r][start_c]['rowspan'] = rowspan
                grid[start_r][start_c]['colspan'] = colspan
                for r in range(start_r, end_r + 1):
                    for c in range(start_c, end_c + 1):
                        if r != start_r or c != start_c:
                            grid[r][c]['covered'] = True
    
    # Step 6: Assign OCR words to cells using word-center containment
    for word in words:
        w_box = word['box']
        # Use the center of the word's bounding box
        w_cx = (w_box[0] + w_box[2]) / 2
        w_cy = (w_box[1] + w_box[3]) / 2
        
        best_r, best_c = -1, -1
        
        # Find which row the center falls into
        for r_idx, (ry_min, ry_max) in enumerate(row_bounds):
            if ry_min <= w_cy <= ry_max:
                best_r = r_idx
                break
        
        # Find which column the center falls into
        for c_idx, (cx_min, cx_max) in enumerate(col_bounds):
            if cx_min <= w_cx <= cx_max:
                best_c = c_idx
                break
        
        # Fallback: if center didn't land in any row/col, find nearest
        if best_r == -1:
            best_r = min(range(n_rows), key=lambda i: abs(w_cy - (row_bounds[i][0] + row_bounds[i][1])/2))
        if best_c == -1:
            best_c = min(range(n_cols), key=lambda i: abs(w_cx - (col_bounds[i][0] + col_bounds[i][1])/2))
        
        # If this cell is covered by a span, route the word to the span's anchor cell
        if grid[best_r][best_c]['covered']:
            # Walk backwards to find the anchor
            for ar in range(best_r, -1, -1):
                for ac in range(best_c, -1, -1):
                    cell = grid[ar][ac]
                    if not cell['covered']:
                        if (ar + cell['rowspan'] - 1 >= best_r and 
                            ac + cell['colspan'] - 1 >= best_c):
                            best_r, best_c = ar, ac
                            break
                else:
                    continue
                break
        
        grid[best_r][best_c]['text'].append(word)
    
    # Step 7: Generate HTML
    html = "<table border='1'>\n"
    for r_idx in range(n_rows):
        html += "  <tr>\n"
        for c_idx in range(n_cols):
            cell = grid[r_idx][c_idx]
            if cell['covered']:
                continue
            
            # Sort words left-to-right within the cell
            sorted_words = sorted(cell['text'], key=lambda w: (w['box'][1] // 10, w['box'][0]))
            cell_text = " ".join([w['text'] for w in sorted_words]).strip()
            cell_text = cell_text.replace("<", "&lt;").replace(">", "&gt;")
            
            tag = "th" if r_idx == 0 else "td"
            attrs = ""
            if cell['colspan'] > 1: attrs += f" colspan='{cell['colspan']}'"
            if cell['rowspan'] > 1: attrs += f" rowspan='{cell['rowspan']}'"
            
            html += f"    <{tag}{attrs}>{cell_text}</{tag}>\n"
        html += "  </tr>\n"
    html += "</table>\n"
    
    return html

# Example usage (requires rapidocr-onnxruntime and opencv-python):
try:
    html_output = extract_table_advanced(image, results, model)
    print("\\nExtracted HTML:")
    print(html_output)
    with open("extracted_table.html", "w", encoding="utf-8") as f:
        f.write(html_output)
except Exception as e:
    print(f"OCR Error: {e}\\nDid you run `pip install rapidocr-onnxruntime opencv-python`?")