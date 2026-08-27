# ---------------------------------------------------------------------------
# chest/ocr_gemini.py
# Google Gemini API integration: single-image and batch OCR extraction.
# Handles rate limiting (429), quota exhaustion, and exponential back-off.
# ---------------------------------------------------------------------------

from chest.logger import logger

import os
import io
import cv2
import json
import base64
import time
import random
import threading
import numpy as np
import requests
from PIL import Image

from chest.parser import clean_extracted_article, clean_product_name


# ---------------------------------------------------------------------------
# Gemini API call counter (used for progress reporting and quota tracking)
# ---------------------------------------------------------------------------
_gemini_calls_count = 0
_gemini_calls_lock = threading.Lock()


def get_gemini_calls_count():
    global _gemini_calls_count
    with _gemini_calls_lock:
        return _gemini_calls_count


def reset_gemini_calls_count():
    global _gemini_calls_count
    with _gemini_calls_lock:
        _gemini_calls_count = 0


def increment_gemini_calls_count():
    global _gemini_calls_count
    with _gemini_calls_lock:
        _gemini_calls_count += 1


class GeminiQuotaError(Exception):
    """Raised when Gemini daily API quota is permanently exhausted."""
    pass


# ---------------------------------------------------------------------------
# Single-image Gemini call
# ---------------------------------------------------------------------------

def parse_text_gemini(image_path, api_key):
    logger.debug(f"[Gemini API] Single image request for {image_path}")
    """
    Calls Google Gemini API to extract structured label details.
    Resizes image to max 1024x1024 before sending to bypass 503/Timeout payload limits.
    Returns {name, article, size, size_mfg, color, conf_*, raw_text}.
    """
    with Image.open(image_path) as img:
        img.thumbnail((1024, 1024))
        if img.mode != 'RGB':
            img = img.convert('RGB')
        buffer = io.BytesIO()
        img.save(buffer, format="JPEG", quality=75)
        img_bytes = buffer.getvalue()

    mime_type = "image/jpeg"
    b64_data = base64.b64encode(img_bytes).decode("utf-8")

    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-3.1-flash-lite:generateContent?key={api_key}"
    headers = {"Content-Type": "application/json"}

    payload = {
        "contents": [
            {
                "parts": [
                    {
                        "text": (
                            "You are a data extractor for Russian shoe labels. "
                            "The image may contain TWO stickers: "
                            "1) A MANUFACTURER sticker (usually upper part of image, table-style layout): "
                            "the shoe SIZE appears as a standalone large number 34-46 in the top-left corner, "
                            "with no keyword label before it. "
                            "2) A CZ (Honest Sign) sticker (lower part, white rounded sticker): "
                            "the size appears as a number 34-46 embedded in the product description line "
                            "along with the article code. "
                            "Extract: Name (Наименование, e.g. ТУФЛИ женские), Article (Артикул), "
                            "Size (the size number from the CZ sticker), "
                            "Size_mfg (the size number from the MANUFACTURER sticker top-left — "
                            "leave empty string if not visible), and Color (Цвет). "
                            "Return ONLY a JSON object mapping these keys: "
                            "{'name': string, 'article': string, 'size': string, 'size_mfg': string, "
                            "'color': string, 'confidences': {'name': float, 'article': float, "
                            "'size': float, 'color': float}}. "
                            "Keep values in the language they appear on the label. "
                            "Empty string if not found."
                        )
                    },
                    {
                        "inlineData": {
                            "mimeType": mime_type,
                            "data": b64_data
                        }
                    }
                ]
            }
        ],
        "generationConfig": {
            "responseMimeType": "application/json"
        }
    }

    max_retries = 5
    base_delay = 2.0

    logger.debug(f"[Gemini API] Sending payload to {url}")
    for attempt in range(1, max_retries + 1):
        increment_gemini_calls_count()
        try:
            response = requests.post(url, headers=headers, json=payload, timeout=20)

            if response.status_code == 429:
                if attempt == max_retries:
                    response.raise_for_status()
                delay = base_delay * (2 ** (attempt - 1)) + random.uniform(0, 1.0)
                logger.warning(f"⚠️ [Gemini API] Превышен лимит запросов (429). Ждем {delay:.2f}с... (Попытка {attempt}/{max_retries})")
                time.sleep(delay)
                continue

            response.raise_for_status()

            res_data = response.json()
            text_response = res_data["candidates"][0]["content"]["parts"][0]["text"].strip()

            # Clean hallucinated markdown
            if text_response.startswith('```json'):
                text_response = text_response.replace('```json', '', 1)
            if text_response.endswith('```'):
                text_response = text_response[:-3]
            text_response = text_response.strip()

            # Clean array vs object glitch
            if text_response.startswith('{') and text_response.endswith(']'):
                text_response = text_response[:-1] + '}'

            logger.debug(f"[Gemini API] Raw JSON response: {text_response}")
            result = json.loads(text_response)

            conf = result.get("confidences", {})
            art_val = str(result.get("article", "")).strip()
            return {
                "name":         clean_product_name(str(result.get("name", "")).strip(), art_val),
                "article":      clean_extracted_article(art_val),
                "size":         str(result.get("size", "")).strip(),
                "size_mfg":     str(result.get("size_mfg", "")).strip(),
                "color":        str(result.get("color", "")).strip(),
                "conf_name":    float(conf.get("name", 1.0)),
                "conf_article": float(conf.get("article", 1.0)),
                "conf_size":    float(conf.get("size", 1.0)),
                "conf_color":   float(conf.get("color", 1.0)),
                "raw_text":     text_response
            }

        except (requests.RequestException, Exception) as e:
            if attempt == max_retries:
                raise ValueError(f"❌ ОШИБКА ИИ: Gemini вернул некорректный ответ после {max_retries} попыток. ({str(e)})")
            delay = base_delay * (2 ** (attempt - 1)) + random.uniform(0, 1.0)
            logger.warning(f"⚠️ [Gemini API] Сбой ИИ (ошибка формата или сети): {str(e)}. Повторная отправка через {delay:.2f}с... (Попытка {attempt}/{max_retries})")
            time.sleep(delay)


# ---------------------------------------------------------------------------
# Batch Gemini call (up to 10 images per request)
# ---------------------------------------------------------------------------

def parse_text_gemini_batch(image_paths, api_key):
    logger.debug(f"[Gemini API] Batch request for {len(image_paths)} images")
    """
    Calls Google Gemini API to extract structured label details from a batch of images.
    Returns a dict mapping filenames → extracted fields.
    Raises GeminiQuotaError if daily quota is permanently exhausted.
    """
    if not image_paths:
        return {}

    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-3.1-flash-lite:generateContent?key={api_key}"
    headers = {"Content-Type": "application/json"}

    parts = [
        {
            "text": (
                "You are a data extractor for Russian shoe labels. "
                "Each image may contain TWO stickers: "
                "1) A MANUFACTURER sticker (usually upper part of image, table-style layout): "
                "the shoe SIZE appears as a standalone large number 34-46 in the top-left corner, "
                "with no keyword label before it. "
                "2) A CZ (Honest Sign) sticker (lower part, white rounded sticker): "
                "the size appears as a number 34-46 embedded in the product description line "
                "along with the article code. "
                "For each image extract: Name (Наименование, e.g. ТУФЛИ женские), "
                "Article (Артикул, hyphenated code), "
                "Size (the size number from the CZ sticker), "
                "Size_mfg (the size number from the MANUFACTURER sticker top-left — "
                "leave empty string if manufacturer sticker is not visible), Color (Цвет). "
                "Sizes have NO keyword labels — they are always plain numbers 34-46. "
                "Return ONLY a JSON object. Keys = exact filenames provided. "
                "Values must match: {'name': string, 'article': string, 'size': string, "
                "'size_mfg': string, 'color': string, "
                "'confidences': {'name': float, 'article': float, 'size': float, 'color': float}}. "
                "Empty string if not found."
            )
        }
    ]

    for path in image_paths:
        filename = os.path.basename(path)

        # Load image with cv2 (Cyrillic-safe)
        arr = np.fromfile(path, np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is not None:
            # Resize if still too large
            h, w = img.shape[:2]
            max_side = 1024
            if max(h, w) > max_side:
                scale = max_side / max(h, w)
                img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

            # Encode to JPEG
            _, buffer = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 75])
            b64_data = base64.b64encode(buffer).decode("utf-8")
        else:
            b64_data = ""

        parts.append({"text": f"Filename: {filename}"})
        if b64_data:
            parts.append({"inlineData": {"mimeType": "image/jpeg", "data": b64_data}})

    payload = {
        "contents": [{"parts": parts}],
        "generationConfig": {"responseMimeType": "application/json"}
    }

    max_retries = 5
    base_delay = 2.0

    logger.debug(f"[Gemini API] Sending payload to {url}")
    for attempt in range(1, max_retries + 1):
        increment_gemini_calls_count()
        try:
            # Slightly longer timeout for batch requests
            response = requests.post(url, headers=headers, json=payload, timeout=45)

            if response.status_code == 429:
                if ("quota" in response.text.lower()
                        or "exhausted" in response.text.lower()
                        or "RESOURCE_EXHAUSTED" in response.text):
                    raise GeminiQuotaError("Daily quota exhausted")

                if attempt == max_retries:
                    response.raise_for_status()
                delay = base_delay * (2 ** (attempt - 1)) + random.uniform(0, 1.0)
                logger.warning(f"⚠️ [Gemini API BATCH] Превышен лимит запросов (429). Ждем {delay:.2f}с... (Попытка {attempt}/{max_retries})")
                time.sleep(delay)
                continue

            response.raise_for_status()

            res_data = response.json()
            text_response = res_data["candidates"][0]["content"]["parts"][0]["text"].strip()

            if text_response.startswith('```json'):
                text_response = text_response.replace('```json', '', 1)
            if text_response.endswith('```'):
                text_response = text_response[:-3]
            text_response = text_response.strip()

            if text_response.startswith('{') and text_response.endswith(']'):
                text_response = text_response[:-1] + '}'

            logger.debug(f"[Gemini API] Raw JSON response: {text_response}")
            result = json.loads(text_response)

            if isinstance(result, list):
                merged = {}
                for item in result:
                    if isinstance(item, dict):
                        merged.update(item)
                result = merged

            parsed_results = {}
            for fname, data in result.items():
                conf = data.get("confidences", {}) or {}
                art_val = str(data.get("article", "")).strip()
                parsed_results[fname] = {
                    "name":         clean_product_name(str(data.get("name", "")).strip(), art_val),
                    "article":      clean_extracted_article(art_val),
                    "size":         str(data.get("size", "")).strip(),
                    "size_mfg":     str(data.get("size_mfg", "")).strip(),
                    "color":        str(data.get("color", "")).strip(),
                    "conf_name":    float(conf.get("name", 1.0)) if isinstance(conf.get("name"), (int, float)) else 1.0,
                    "conf_article": float(conf.get("article", 1.0)) if isinstance(conf.get("article"), (int, float)) else 1.0,
                    "conf_size":    float(conf.get("size", 1.0)) if isinstance(conf.get("size"), (int, float)) else 1.0,
                    "conf_color":   float(conf.get("color", 1.0)) if isinstance(conf.get("color"), (int, float)) else 1.0,
                    "raw_text":     text_response
                }
            return parsed_results

        except GeminiQuotaError:
            raise
        except (requests.RequestException, Exception) as e:
            if attempt == max_retries:
                raise ValueError(f"❌ ОШИБКА ИИ: Пакет из {len(image_paths)} фото не удался после {max_retries} попыток. ({str(e)})")
            delay = base_delay * (2 ** (attempt - 1)) + random.uniform(0, 1.0)
            logger.warning(f"⚠️ [Gemini API BATCH] Сбой ИИ (ошибка формата или сети): {str(e)}. Повторная отправка через {delay:.2f}с... (Попытка {attempt}/{max_retries})")
            time.sleep(delay)
