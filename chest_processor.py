"""
chest_processor.py — backwards compatibility shim.

All logic has been moved into the `chest` package:
    chest/barcode.py    — DataMatrix / KIZ decoding
    chest/image.py      — image pre-processing (deblur, crop)
    chest/ocr_paddle.py — PaddleOCR ONNX pipeline
    chest/ocr_gemini.py — Google Gemini API (single + batch)
    chest/parser.py     — regex parser for shoe labels
    chest/report.py     — Excel statistics + GTIN consensus

Importing from `chest_processor` continues to work unchanged.
"""
from chest.barcode import decode_data_matrix, extract_gtin_and_raw_kiz
from chest.image import deblur_image, smart_crop_stickers
from chest.logger import logger
from chest.ocr_gemini import (
    GeminiQuotaError,
    get_gemini_calls_count,
    increment_gemini_calls_count,
    parse_text_gemini,
    parse_text_gemini_batch,
    reset_gemini_calls_count,
)
from chest.ocr_paddle import parse_text_paddle_onnx
from chest.parser import clean_extracted_article, clean_product_name
from chest.report import add_statistics_sheet, apply_gtin_consensus
