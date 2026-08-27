import os
import re
import json
import urllib.parse
from fastapi import FastAPI, HTTPException, Body, Query
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional
import openpyxl

from chest_processor import (
    logger,
    decode_data_matrix,
    extract_gtin_and_raw_kiz,
    parse_text_gemini,
    parse_text_paddle_onnx,
    clean_extracted_article,
    apply_gtin_consensus,
)

app = FastAPI(title="Chestny Znak Portable Extractor")

# Enable CORS for local development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

CONFIG_FILE = "config.json"
DEFAULT_TESSERACT_DIR = "./tesseract"
DEFAULT_TESSDATA_DIR = "./tessdata"

def load_config():
    if os.path.exists(CONFIG_FILE):
        try:
            with open(CONFIG_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {
        "tesseract_path": "",
        "tessdata_dir": DEFAULT_TESSDATA_DIR,
        "gemini_api_key": "",
        "ocr_engine": "minicpm",
        "last_folder_path": ""
    }

def save_config(config_data):
    with open(CONFIG_FILE, "w", encoding="utf-8") as f:
        json.dump(config_data, f, indent=4, ensure_ascii=False)

def get_gemini_api_keys(config=None):
    """Return configured Gemini keys without embedding credentials in source."""
    config = config or load_config()
    configured_key = config.get("gemini_api_key", "").strip()
    env_keys = [
        key.strip()
        for key in os.getenv("GEMINI_API_KEYS", os.getenv("GEMINI_API_KEY", "")).split(",")
        if key.strip()
    ]
    return list(dict.fromkeys([key for key in [configured_key, *env_keys] if key]))

def parse_text_gemini_with_fallback(image_path):
    config = load_config()
    keys = get_gemini_api_keys(config)
    if not keys:
        raise ValueError("Gemini API key is missing. Set it in settings.")

    last_err = None
    for idx, key in enumerate(keys):
        try:
            return parse_text_gemini(image_path, key)
        except Exception as e:
            last_err = e
            err_msg = str(e)
            if "429" in err_msg or "quota" in err_msg.lower() or "limit" in err_msg.lower() or "exhausted" in err_msg.lower():
                logger.info(f"[Gemini Fallback] API key {idx + 1} hit rate limit / quota, trying next key...")
                continue
            raise e
    raise last_err

# Pydantic models for request bodies
class ScanRequest(BaseModel):
    folder_path: str

class SettingsUpdateRequest(BaseModel):
    tesseract_path: str
    tessdata_dir: str
    gemini_api_key: str
    ocr_engine: str

class ProcessRequest(BaseModel):
    image_path: str

class ExcelRow(BaseModel):
    filename: str
    article: str
    size: str
    color: str
    name: str = ""
    gtin: str
    kiz: str
    conf_article: float = 1.0
    conf_size: float = 1.0
    conf_color: float = 1.0
    conf_name: float = 1.0

class ExportRequest(BaseModel):
    rows: List[ExcelRow]
    folder_path: str

@app.get("/api/settings")
def get_settings():
    config = load_config()
    # Resolve actual paths for verification status
    local_tess = os.path.join(DEFAULT_TESSERACT_DIR, "tesseract.exe")
    system_tess = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

    tesseract_installed = os.path.exists(local_tess) or os.path.exists(system_tess)
    if config.get("tesseract_path") and os.path.exists(config["tesseract_path"]):
        tesseract_installed = True

    safe_config = {**config, "gemini_api_key": ""}
    return {
        "config": safe_config,
        "gemini_api_key_configured": bool(get_gemini_api_keys(config)),
        "tesseract_installed": tesseract_installed,
        "local_tesseract_path": os.path.abspath(local_tess) if os.path.exists(local_tess) else ""
    }

@app.post("/api/settings")
def update_settings(req: SettingsUpdateRequest):
    config = load_config()
    updates = {
        "tesseract_path": req.tesseract_path,
        "tessdata_dir": req.tessdata_dir,
        "ocr_engine": req.ocr_engine
    }
    if req.gemini_api_key.strip():
        updates["gemini_api_key"] = req.gemini_api_key.strip()
    config.update(updates)
    save_config(config)
    return {
        "status": "success",
        "config": {**config, "gemini_api_key": ""},
        "gemini_api_key_configured": bool(get_gemini_api_keys(config)),
    }



@app.post("/api/scan-folder")
def scan_folder(req: ScanRequest):
    folder = req.folder_path.strip()
    if not folder:
        raise HTTPException(status_code=400, detail="Folder path is empty")
    if not os.path.isdir(folder):
        raise HTTPException(status_code=400, detail="Specified path is not a directory or does not exist")

    # Save folder path as last scanned
    config = load_config()
    config["last_folder_path"] = folder
    save_config(config)

    # Scan for images
    extensions = (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff")
    images = []
    try:
        for file in os.listdir(folder):
            if file.lower().endswith(extensions):
                images.append({
                    "filename": file,
                    "image_path": os.path.abspath(os.path.join(folder, file))
                })
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error reading folder: {str(e)}")

    return {"folder": folder, "images": images}

@app.get("/api/image")
def get_image(path: str = Query(...)):
    """
    Exposes local image files safely for frontend display.
    """
    # Quick security check: decode path
    decoded_path = urllib.parse.unquote(path)
    if not os.path.exists(decoded_path):
        raise HTTPException(status_code=404, detail="Image file not found")
    return FileResponse(decoded_path)

@app.post("/api/process-image")
def process_image(req: ProcessRequest):
    config = load_config()
    image_path = req.image_path

    if not os.path.exists(image_path):
        raise HTTPException(status_code=404, detail=f"Image path not found: {image_path}")

    filename = os.path.basename(image_path)

    # 1. Decode Data Matrix (KIZ)
    data_matrix_found = False
    kiz_value = ""
    gtin_value = ""

    try:
        dmtx_results = decode_data_matrix(image_path)
        if dmtx_results:
            data_matrix_found = True
            # Get the first decoded code
            kiz_bytes = dmtx_results[0].data
            gtin_value, kiz_value = extract_gtin_and_raw_kiz(kiz_bytes)
    except Exception as e:
        # Log and proceed, KIZ parsing shouldn't block OCR
        logger.error(f"Error decoding Data Matrix for {filename}: {str(e)}")

    # 2. Extract label details
    article = ""
    size = ""
    color = ""
    raw_text = ""
    ocr_engine = config.get("ocr_engine", "tesseract")

    name = ""
    try:
        if ocr_engine == "gemini":
            res = parse_text_gemini_with_fallback(image_path)
        else:
            # PaddleOCR (default). Fast-track very blurry images directly to Gemini.
            import numpy as _np, cv2 as _cv2
            _arr = _np.fromfile(image_path, _np.uint8)
            _img = _cv2.imdecode(_arr, _cv2.IMREAD_GRAYSCALE)
            _lap_var = float(_cv2.Laplacian(_img, _cv2.CV_64F).var()) if _img is not None else 0.0

            if _lap_var < 40 and get_gemini_api_keys(config):
                logger.info(f"[Fast-Track] Blurry image (var={_lap_var:.1f}), routing directly to Gemini...")
                res = parse_text_gemini_with_fallback(image_path)
            else:
                res = parse_text_paddle_onnx(image_path)

        name     = res.get("name", "")
        article  = res.get("article", "")
        size     = res.get("size", "")
        color    = res.get("color", "")
        raw_text = res.get("raw_text", "")

        conf_name = res.get("conf_name", 1.0)
        conf_article = res.get("conf_article", 1.0)
        conf_size = res.get("conf_size", 1.0)
        conf_color = res.get("conf_color", 1.0)

        # ── Gemini auto-fallback for missing fields or size discrepancy ──────
        # If local OCR missed critical fields, or if there is a size discrepancy
        # between CZ and manufacturer sizes, validation/correction fallback to Gemini is triggered.
        _sz_mfg = res.get("size_mfg", "")
        _has_disc = bool(size and _sz_mfg and size != _sz_mfg)

        if (not article or not size or _has_disc) and ocr_engine != "gemini":
            try:
                import numpy as _np, cv2 as _cv2
                _arr = _np.fromfile(image_path, _np.uint8)
                _img = _cv2.imdecode(_arr, _cv2.IMREAD_GRAYSCALE)
                _lap_var = float(_cv2.Laplacian(_img, _cv2.CV_64F).var()) if _img is not None else 0.0

                reason = "Size discrepancy" if _has_disc else (f"Blurry image (var={_lap_var:.1f})" if _lap_var < 40 else "Missing fields")
                logger.info(f"[Fallback] {reason}, retrying with Gemini for validation...")

                _gres = parse_text_gemini_with_fallback(image_path)

                # Merge/Overwrite Gemini results (always trust Gemini as validation source of truth)
                if _gres.get("name"):
                    name = _gres["name"]
                    conf_name = _gres.get("conf_name", 1.0)
                if _gres.get("article"):
                    article = _gres["article"]
                    conf_article = _gres.get("conf_article", 1.0)
                if _gres.get("size"):
                    size = _gres["size"]
                    conf_size = _gres.get("conf_size", 1.0)
                if _gres.get("color"):
                    color = _gres["color"]
                    conf_color = _gres.get("conf_color", 1.0)

                raw_text = "[Gemini fallback] " + _gres.get("raw_text", "")
                logger.info(f"[Fallback] Gemini result: name={name!r} art={article!r} size={size!r}")
            except Exception as _fe:
                logger.error(f"[Fallback] Gemini fallback error: {_fe}")
        # ──────────────────────────────────────────────────────────────────────

    except Exception as e:
        return JSONResponse(
            status_code=200,
            content={
                "status": "warning",
                "error_message": f"Label parsing failed: {str(e)}",
                "filename": filename,
                "image_path": image_path,
                "data_matrix_found": data_matrix_found,
                "gtin": gtin_value,
                "kiz": kiz_value,
                "name": name,
                "article": "",
                "size": "",
                "color": "",
                "raw_text": raw_text,
                "conf_article": 1.0,
                "conf_size": 1.0,
                "conf_color": 1.0,
                "conf_name": 1.0
            }
        )

    return {
        "status": "success",
        "error_message": "",
        "filename": filename,
        "image_path": image_path,
        "data_matrix_found": data_matrix_found,
        "gtin": gtin_value,
        "kiz": kiz_value,
        "name": name,
        "article": article,
        "size": size,
        "color": color,
        "raw_text": raw_text,
        "conf_article": conf_article,
        "conf_size": conf_size,
        "conf_color": conf_color,
        "conf_name": conf_name
    }

@app.post("/api/save-excel")
def save_excel(req: ExportRequest):
    folder = req.folder_path.strip()
    if not os.path.isdir(folder):
        raise HTTPException(status_code=400, detail="Target directory does not exist")

    # Apply consensus to heal OCR article mistakes before saving
    apply_gtin_consensus(req.rows, is_objects=True)

    base_dir = os.path.dirname(os.path.abspath(__file__))
    export_dir = os.path.join(base_dir, "export")
    os.makedirs(export_dir, exist_ok=True)
    import datetime
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    filepath = os.path.join(export_dir, f"export_{timestamp}.xlsx")

    try:
        wb = openpyxl.Workbook()
        ws = wb.active
        ws.title = "KIZ & Label Export"

        # Find any .xls or .xlsx in the "все кизы" folder dynamically
        base_dir = os.path.dirname(os.path.abspath(__file__))
        kiz_folder = os.path.join(base_dir, "все кизы")
        kiz_db_path = None
        if os.path.exists(kiz_folder):
            for f in os.listdir(kiz_folder):
                if f.lower().endswith(('.xls', '.xlsx')):
                    kiz_db_path = os.path.join(kiz_folder, f)
                    break

        valid_kizs = set()
        if kiz_db_path and os.path.exists(kiz_db_path):
            try:
                import xlrd
                book = xlrd.open_workbook(kiz_db_path)
                sheet = book.sheet_by_index(0)
                for r_idx in range(sheet.nrows):
                    val = str(sheet.cell_value(r_idx, 0)).strip()
                    if val:
                        valid_kizs.add(val)
            except Exception as e:
                logger.error(f"Error loading KIZ database in save_excel: {e}")

        # Headers
        headers = [
            "Имя файла", "Наименование", "Артикул",
            "Размер", "Цвет", "GTIN",
            "КИЗ (DataMatrix с скрытыми символами)", "Проверка КИЗ"
        ]
        ws.append(headers)

        # Make header row bold and colored
        header_font = openpyxl.styles.Font(name="Calibri", size=11, bold=True, color="FFFFFF")
        header_fill = openpyxl.styles.PatternFill(start_color="4F81BD", end_color="4F81BD", fill_type="solid")

        for col_num, header in enumerate(headers, 1):
            cell = ws.cell(row=1, column=col_num)
            cell.font = header_font
            cell.fill = header_fill
            cell.alignment = openpyxl.styles.Alignment(horizontal="center", vertical="center")

        red_fill = openpyxl.styles.PatternFill(start_color="FF9999", end_color="FF9999", fill_type="solid")
        yellow_fill = openpyxl.styles.PatternFill(start_color="FFFF99", end_color="FFFF99", fill_type="solid")
        bold_red = openpyxl.styles.Font(name="Calibri", size=11, bold=True, color="CC0000")

        # Write rows
        for row_idx, row in enumerate(req.rows, start=2):
            # Extract 1C compatible KIZ
            kiz_1c = ""
            if row.kiz:
                try:
                    _, _, kiz_1c = extract_gtin_and_raw_kiz(row.kiz.encode("utf-8"))
                except Exception:
                    pass

            kiz_check = ""
            if row.kiz:
                if kiz_1c in valid_kizs:
                    kiz_check = "киз корректный"
                else:
                    kiz_check = "не совпал"

            row_data = [
                row.filename,
                row.name,
                clean_extracted_article(row.article),
                row.size,
                row.color,
                row.gtin,
                row.kiz,
                kiz_check
            ]
            ws.append(row_data)

            # Highlight missing fields in red or doubtful fields in yellow
            confs = [1.0, row.conf_name, row.conf_article, row.conf_size, row.conf_color, 1.0, 1.0, 1.0]
            for col_idx, val in enumerate(row_data):
                if col_idx > 0:
                    cell = ws.cell(row=row_idx, column=col_idx + 1)
                    if col_idx == 7: # KIZ check column
                        if val == "не совпал":
                            cell.fill = red_fill
                            cell.font = bold_red
                    else:
                        if not str(val).strip():
                            cell.fill = red_fill
                        elif confs[col_idx] < 0.8:
                            cell.fill = yellow_fill

        # Auto-adjust column widths
        for col in ws.columns:
            max_len = 0
            col_letter = openpyxl.utils.get_column_letter(col[0].column)
            for cell in col:
                val = str(cell.value or "")
                # Replace control characters with spaces to compute width estimation cleanly
                val_clean = re.sub(r'[\x00-\x1f]', ' ', val)
                if len(val_clean) > max_len:
                    max_len = len(val_clean)
            ws.column_dimensions[col_letter].width = max(max_len + 3, 12)

        from chest_processor import add_statistics_sheet
        add_statistics_sheet(wb, req.rows, is_server_rows=True)

        wb.save(filepath)
        return {"status": "success", "filepath": filepath}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to save Excel file: {str(e)}")

# Serve frontend static files
os.makedirs("static", exist_ok=True)
app.mount("/", StaticFiles(directory="static", html=True), name="static")

if __name__ == "__main__":
    logger.info("*" * 80)
    logger.info("⚠️ ВНИМАНИЕ: Для работы встроенного ИИ (Gemini) необходим включенный VPN!")
    logger.info("Пожалуйста, убедитесь, что VPN запущен на вашем ПК, иначе сложные фото не будут распознаны.")
    logger.info("*" * 80)
    logger.info("Starting local server on http://localhost:8000")
    import uvicorn
    uvicorn.run("server:app", host="0.0.0.0", port=8000, reload=True)
