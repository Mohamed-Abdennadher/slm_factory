"""MiniCPM-V 2.6 inference via llama-server (OpenAI-compatible API).

Usage:
    from models.mini_cpm import ask_image

    answer = ask_image("path/to/image.png", "Describe this image in detail.")
    print(answer)
"""




from __future__ import annotations

import atexit
import base64
import time
from pathlib import Path
from typing import Optional

import requests

MARKDOWN = """Tableau 1 : Degré de respect du délai de dépôt auprès du CMF des documents approuvés par les AGO tenues en 2020 par les sociétés admises à la cote (répartition par secteur).

|                              |        |         |         | D           | OCUMENTS DEFINITIFS           | (EXERCICE 2019)               |          |        |                                 |                        |
| ------------------------------| --------| ---------| ---------| -------------| -------------------------------| -------------------------------| ----------| --------| ---------------------------------| ------------------------|
| Dépôt                        | Total  | Banques | SECTEU  | R FINANCIER | Sociétés<br>d'investissements | COMMERCE<br>&<br>DISTRIBUTION | SERVICES | Si     | ECTEUR INDUST Agro- alimentaire | RIEL<br>Manufacturière |
|                              |        |         |         |             |                               |                               |          |        |                                 |                        |
| TOTAL SOCIETES               | 81     | 12      | 4       | 7           | 3                             | 3                             | 22       | 6      | 4                               | 20                     |
| TOTAL SOCIETES AYANT DEPOSE  | 73     | 12      | 4       | 7           | 3                             | 3                             | 17       | 5      | 4                               | 18                     |
| En pourcentage               | 90.12% | 100.00% | 100.00% | 100.00%     | 100.00%                       | 100.00%                       | 77.27%   | 83.33% | 100.00%                         | 90.00%                 |
| DEPÔT DANS LES DELAIS        | 32     | 8       | 3       | 6           | 2                             | 1                             | 7        | 2      | 2                               | 1                      |
| En pourcentage               | 43.84% | 66.67%  | 75.00%  | 85.71%      | 66.67%                        | 33.33%                        | 41.18%   | 40.00% | 50.00%                          | 5.56%                  |
| DEPÔT EN RETARD              | 41     | 4       | 1       | 1           | 1                             | 2                             | 10       | 3      | 2                               | 17                     |
| En pourcentage               | 56.16% | 33.33%  | 25.00%  | 14.29%      | 33.33%                        | 66.67%                        | 58.82%   | 60.00% | 50.00%                          | 94.44%                 |
| * Inférieur à une semaine    | 19     | 3       | 1       | 1           | 0                             | 1                             | 5        | 3      | 0                               | 5                      |
| En pourcentage               | 26.03% | 25.00%  | 25.00%  | 14.29%      | 33.33%                        | 33.33%                        | · ·      | 60.00% | 0.00%                           | 27.78%                 |
| * Entre une et deux semaines | 10     | 1       | 0       | 0           | 1                             | 0                             | 2        | 0      | 1                               | 5                      |
| En pourcentage               | 13.70% | 8.33%   | 0.00%   | 0.00%       | 33.33%                        | 0.00%                         | 11.76%   | 0.00%  | 25.00%                          | 27.78%                 |
| *Plus de 2 semaines          | 12     | 0       | 0       | 0           | 0                             | 1                             | 3        | 0      | 1                               | 7                      |
| En pourcentage               | 16.44% | 0.00%   | 0.00%   | 0.00%       | 0.00%                         | 33.33%                        | 17.65%   | 0.00%  | 25.00%                          | 38.89%                 |
| ABSENCE DE DEPOT*            | 8      | 0       | 0       | 0           | 0                             | 0                             | 5        | 1      | 0                               | 2                      |
| En pourcentage               | 9.88%  | 0.00%   | 0.00%   | 0.00%       | 0.00%                         | 0.00%                         | 22.73%   | 16.67% | 0.00%                           | 10.00%                 |


"""






# ── Configuration ────────────────────────────────────────────────────────────

LLAMA_SERVER = r"C:\dev\llama-cpp\llama-server.exe"
MODEL_PATH = r"D:\llamacpp\models\minicpm-v-2_6-q4_k_m.gguf"
MMPROJ_PATH = r"D:\llamacpp\models\minicpm-v-2_6-mmproj.gguf"

HOST = "127.0.0.1"
PORT = 8090
CTX_SIZE = 4096
N_GPU_LAYERS = 99

BASE_URL = f"http://{HOST}:{PORT}"

# ── Internals ────────────────────────────────────────────────────────────────

_server_proc = None


def _image_to_data_url(image_path: str) -> str:
    path = Path(image_path)
    mime = {
        ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
        ".webp": "image/webp", ".gif": "image/gif", ".bmp": "image/bmp",
    }.get(path.suffix.lower(), "image/png")
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def _ensure_server():
    """Start llama-server if it isn't already running."""
    global _server_proc

    # Check if server is already reachable
    try:
        r = requests.get(f"{BASE_URL}/health", timeout=2)
        if r.json().get("status") == "ok":
            print("Server already running ✓")
            return
    except (requests.ConnectionError, requests.Timeout):
        pass

    # Already spawned by us?
    if _server_proc is not None and _server_proc.poll() is None:
        return

    import subprocess
    import threading

    cmd = [
        LLAMA_SERVER,
        "--model", MODEL_PATH,
        "--mmproj", MMPROJ_PATH,
        "--host", HOST,
        "--port", str(PORT),
        "--ctx-size", str(CTX_SIZE),
        "--n-gpu-layers", str(N_GPU_LAYERS),
    ]
    print(f"Starting llama-server on {HOST}:{PORT} …")
    print(f"  cmd: {' '.join(cmd)}")
    _server_proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    atexit.register(stop_server)

    # Stream server logs in background so we can see loading progress
    def _stream_logs():
        for line in _server_proc.stdout:
            print(f"  [llama] {line.rstrip()}")

    log_thread = threading.Thread(target=_stream_logs, daemon=True)
    log_thread.start()

    # Wait until ready (300s — large models need time to load)
    deadline = time.time() + 300
    while time.time() < deadline:
        # Check if process crashed
        if _server_proc.poll() is not None:
            raise RuntimeError(
                f"llama-server exited with code {_server_proc.returncode} before becoming ready"
            )
        try:
            r = requests.get(f"{BASE_URL}/health", timeout=2)
            if r.json().get("status") == "ok":
                print("Server ready ✓")
                return
        except (requests.ConnectionError, requests.Timeout):
            pass
        time.sleep(2)
    raise TimeoutError("llama-server did not start within 300s")


def stop_server():
    """Terminate the llama-server if we started it."""
    global _server_proc
    if _server_proc is not None and _server_proc.poll() is None:
        print("Shutting down llama-server …")
        _server_proc.terminate()
        _server_proc.wait(timeout=10)
        _server_proc = None


# ── Public API ───────────────────────────────────────────────────────────────

def ask_image(
    image_path: str,
    prompt: str,
    max_tokens: int = 1024,
    temperature: float = 0.2,
    system_prompt: Optional[str] = None,
) -> str:
    """Send an image + instruction prompt to MiniCPM-V and return the response.

    Parameters
    ----------
    image_path : str
        Path to an image file (PNG, JPG, WEBP, etc.).
    prompt : str
        The instruction / question about the image.
    max_tokens : int
        Maximum tokens to generate.
    temperature : float
        Sampling temperature (0 = greedy).
    system_prompt : str | None
        Optional system message prepended to the conversation.

    Returns
    -------
    str
        The model's text response.
    """
    _ensure_server()

    if not Path(image_path).is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")

    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})

    messages.append({
        "role": "user",
        "content": [
            {"type": "image_url", "image_url": {"url": _image_to_data_url(image_path)}},
            {"type": "text", "text": prompt},
        ],
    })

    payload = {
        "model": "minicpm-v",
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": False,
    }

    t = time.perf_counter()
    resp = requests.post(
        f"{BASE_URL}/v1/chat/completions",
        headers={"Content-Type": "application/json"},
        json=payload,
        timeout=300,
    )
    resp.raise_for_status()
    elapsed = time.perf_counter() - t

    result = resp.json()
    answer = result["choices"][0]["message"]["content"]
    usage = result.get("usage", {})
    print(f"⏱ {elapsed:.1f}s  (prompt={usage.get('prompt_tokens','?')}, "
          f"completion={usage.get('completion_tokens','?')} tokens)")

    return answer


# ── Prompts ──────────────────────────────────────────────────────────────────

TABLE_VALIDATION_SYSTEM_PROMPT = """\
You are a Table Extraction Validator. You receive an image of a table and a \
markdown representation of that table. Your job is to compare the markdown \
against the image and classify the extraction as COMPLIANT or NOT COMPLIANT.

### Evaluation criteria (check each one):

1. **Structure** — Does the markdown have the same number of rows and columns \
as the image? Are merged cells (colspan/rowspan) handled correctly? Are header \
rows properly separated from data rows?

2. **Headers** — Do the column and row headers in the markdown exactly match \
the text visible in the image? Are multi-level headers preserved?

3. **Data values** — Are all cell values (numbers, percentages, text) \
faithfully reproduced? Flag any value that differs from the image, even by a \
single character or digit.

4. **Cell alignment** — Is every value placed in the correct row and column? \
Flag any value that appears shifted to the wrong cell.

5. **Completeness** — Are any rows, columns, or cells missing? Are any extra \
rows or columns present that do not exist in the image?

### Output format (strict):

```
VERDICT: COMPLIANT
```

or

```
VERDICT: NOT COMPLIANT

ISSUES:
- [STRUCTURE] <description>
- [HEADER] <description>
- [DATA] <description>
- [ALIGNMENT] <description>
- [MISSING] <description>
```

Rules:
- Only flag issues you can clearly see by comparing the image to the markdown.
- Do NOT guess or infer values that are not visible in the image.
- Be precise: quote the wrong value and the expected value.
- If the table is fully compliant, say so — do not invent issues.\
"""


# ── Quick test ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    test_image = r"C:\Users\Mohamed\Pictures\Screenshots\Screenshot 2026-07-12 130918.png"
    test_prompt = f"Compare this image of a table with the following markdown extraction and classify it.\n\n{MARKDOWN}"

    response = ask_image(
        test_image,
        test_prompt,
        system_prompt=TABLE_VALIDATION_SYSTEM_PROMPT,
        max_tokens=2048,
    )
    print("\n" + "═" * 60)
    print(response)
    print("═" * 60)
