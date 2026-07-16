#!/usr/bin/env python3
"""
nuextract_extract.py — Extract structured JSON from an image using
NuExtract-2.0-4B served locally via llama.cpp (llama-server).

Setup:
    pip install openai

Usage:
    Just edit the CONFIG section below and run:
        python nuextract_extract.py

Notes:
    - NuExtract works by taking a JSON "template" whose leaf values describe
      the TYPE of data to extract (not the data itself), e.g. "verbatim-string",
      "number", "date-time", or an enum like ["yes", "no"]. Edit TEMPLATE below.
    - llama.cpp does not support vllm's chat_template_kwargs, so the template
      has to be embedded directly into the prompt text (this is the officially
      documented pattern for NuExtract + llama.cpp).
    - NuExtract-2.0-4B is a vision-language model and needs a matching mmproj
      GGUF loaded alongside it to actually process images. If results come back
      empty/wrong, confirm llama-server picked up an mmproj file for this model.
"""

import base64
import json
import mimetypes
import sys
from pathlib import Path

from openai import OpenAI

# ============================== CONFIG ====================================

# Path to the image you want to extract data from.
IMAGE_PATH = r"C:\Users\Mohamed\Downloads\_rescue_p3_pic2.png"

# Where llama-server is listening.
SERVER_URL = "http://localhost:8081/v1"

# Must match the preset name llama-server printed at startup.
MODEL_NAME = "NuExtract-2.0-4B-Q4_K_M"

# Extraction template — edit this to match what you actually want to pull
# out of your documents. Supported leaf types: verbatim-string, string,
# integer, number, date-time, enum (["a","b"]), multi-label ([["a","b"]]),
# arrays of any of the above, and nested objects.
TEMPLATE = {
    "chart_type": ["bar", "line", "pie", "scatter", "area", "other"],
    "title": "verbatim-string",
    "x_axis_label": "verbatim-string",   # null for pie/donut charts
    "y_axis_label": "verbatim-string",   # null for pie/donut charts
    "unit": "verbatim-string",           # e.g. "%", "MDT", "thousands"
    "series": [
        {
            "name": "verbatim-string",   # legend label, or null if single-series
            "data_points": [
                {
                    "label": "verbatim-string",  # x-axis category/tick, or pie slice name
                    "value": "number"
                }
            ]
        }
    ]
}

# ============================================================================


def image_to_data_url(image_path: Path) -> str:
    """Encode a local image file as a base64 data: URL."""
    mime_type, _ = mimetypes.guess_type(image_path.name)
    if mime_type is None:
        mime_type = "image/png"
    data = image_path.read_bytes()
    b64 = base64.b64encode(data).decode("utf-8")
    return f"data:{mime_type};base64,{b64}"


def extract(image_path: Path, template: dict, server_url: str, model: str) -> dict:
    client = OpenAI(api_key="EMPTY", base_url=server_url)

    template_str = json.dumps(template, indent=4)
    image_data_url = image_to_data_url(image_path)

    response = client.chat.completions.create(
        model=model,
        temperature=0.0,  # NuExtract should be run near-zero temperature
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": f"# Template:\n{template_str}\n<image>",
                    },
                    {
                        "type": "image_url",
                        "image_url": {"url": image_data_url},
                    },
                ],
            }
        ],
    )

    raw = response.choices[0].message.content.strip()

    # Some quantized/served setups wrap output in ```json fences - strip if present
    if raw.startswith("```"):
        raw = raw.strip("`")
        if raw.lower().startswith("json"):
            raw = raw[4:].strip()

    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        print("Warning: model output was not valid JSON. Raw output was:", file=sys.stderr)
        print(raw, file=sys.stderr)
        raise


def main():
    image_path = Path(IMAGE_PATH)
    if not image_path.exists():
        sys.exit(f"Image not found: {image_path}")

    result = extract(image_path, TEMPLATE, SERVER_URL, MODEL_NAME)

    output_str = json.dumps(result, indent=2, ensure_ascii=False)
    print(output_str)



if __name__ == "__main__":
    main()