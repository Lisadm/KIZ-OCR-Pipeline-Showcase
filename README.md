# KIZ OCR Pipeline

Public, sanitized showcase of a production-oriented computer-vision pipeline for Russian shoe-label processing. It extracts product attributes and GS1 DataMatrix marking data (GTIN/KIZ), validates uncertain OCR results with an optional multimodal model, and exports operator-ready Excel reports.

The repository contains no customer photographs, real marking codes, exports, credentials, or private production history. All examples and tests use synthetic values.

## Browser demo

[Open KIZ Vision Extractor on GitHub Pages](https://lisadm.github.io/KIZ-OCR-Pipeline-Showcase/).

Select labels and compare their OCR articles by GTIN. The result shows corrections and rows that need review. Download the Excel report to see both the original and checked articles.

The demo uses prepared DataMatrix text and simulated OCR. The browser extracts fields from that text, checks the selected rows, and creates the workbook locally. It uses a strict majority rule. See the [offline demo](#offline-demo) to run the Python decoder on the synthetic images.

## Why this project is interesting

- **Local-first OCR:** PaddleOCR models run through ONNX Runtime on CPU or CUDA.
- **Selective cloud fallback:** Gemini is called only for blurry images, missing critical fields, or conflicting sizes.
- **Layout-aware extraction:** deterministic parsing turns noisy OCR text into article, size, color, and product name fields.
- **GS1/DataMatrix processing:** KIZ payloads are decoded and converted to a 1C-compatible representation.
- **Cross-image correction:** majority voting by GTIN repairs repeated OCR mistakes.
- **Operational output:** the FastAPI application produces a reviewed Excel workbook with validation markers and statistics.

```mermaid
flowchart LR
    A[Label photo] --> B[Rotation and preprocessing]
    B --> C[DataMatrix decoder]
    B --> D[PaddleOCR ONNX]
    D --> E[Layout-aware parser]
    E --> F{Critical fields reliable?}
    F -- yes --> G[GTIN consensus]
    F -- no --> H[Optional Gemini validation]
    H --> G
    C --> G
    G --> I[Excel report]
```

## Repository map

| Path | Responsibility |
| --- | --- |
| `chest/barcode.py` | DataMatrix decoding and GS1/KIZ extraction |
| `chest/image.py` | Image preprocessing and sticker cropping |
| `chest/ocr_paddle.py` | ONNX detection, orientation and recognition pipeline |
| `chest/ocr_gemini.py` | Optional single-image and batch validation adapter |
| `chest/parser.py` | Layout-aware deterministic field extraction |
| `chest/report.py` | GTIN consensus, statistics and report helpers |
| `server.py` | Local FastAPI application and Excel export |
| `static/` | Lightweight operator interface |

## Offline demo

```sh
python -m pip install "openpyxl>=3.1,<4"
python -m chest.demo sample.xlsx
```

Open the workbook to see three synthetic rows: one simulated OCR article differs
from the other two, GTIN consensus corrects it, and the original value remains
visible for comparison. The second sheet summarizes the corrected rows.
The quick demo uses simulated OCR text and barcode data. To exercise the image
decoder, install the decoder dependencies and run the same demo with the scan flag.

```sh
python -m pip install "opencv-python>=4.11,<5" "zxing-cpp>=2.3,<3"
python -m chest.demo --scan-barcodes scanned-sample.xlsx
```

In scan mode the demo renders three temporary DataMatrix images with synthetic
text, reads them through the image decoder, then exports the workbook.
Both modes use simulated OCR text, run offline after setup, and require a new
output file. The full image pipeline setup is below.

## Local setup

Python 3.11 or newer is recommended.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python download_models.py
python server.py
```

Open `http://localhost:8000`. The interface intentionally works with folders on the same machine and should not be exposed directly to the internet.

Gemini validation is optional. Set `GEMINI_API_KEY` in the environment or enter a key in the local settings UI. Never commit `config.json` or `.env`; both are ignored. Multiple local fallback keys can be supplied as a comma-separated `GEMINI_API_KEYS` value.

The model downloader uses the Apache-2.0-licensed [`monkt/paddleocr-onnx`](https://huggingface.co/monkt/paddleocr-onnx) repository. Model binaries are intentionally excluded from Git.

## Verification

```powershell
python -m pytest
python -m compileall chest server.py download_models.py
node --test tests/browser_demo.test.mjs
```

The focused test suite covers synthetic GS1 parsing, label-field extraction, and GTIN consensus. Performance and fallback-rate figures are intentionally omitted until measured on a reproducible public dataset.

## Privacy boundary

This showcase demonstrates the reusable engineering core. Customer imagery, real KIZ values, production exports, operational configuration, and deployment details remain in the private repository.
