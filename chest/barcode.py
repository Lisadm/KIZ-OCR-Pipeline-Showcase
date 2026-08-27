# ---------------------------------------------------------------------------
# chest/barcode.py
# DataMatrix barcode decoding and GS1 KIZ extraction.
# ---------------------------------------------------------------------------

import re

import logging
logger = logging.getLogger(__name__)


def decode_data_matrix(image_path):
    logger.debug(f"[Barcode] Attempting to decode DataMatrix from {image_path}")
    """
    Decodes the Data Matrix barcode from the image.
    Strategy:
      1. zxing-cpp (fast C++ decoder) — tries all rotations automatically, ~10-50ms
    """
    try:
        import cv2
        import numpy as np
        import zxingcpp
    except ImportError as exc:
        logger.warning("DataMatrix decoding dependencies are unavailable: %s", exc)
        return []

    # Load image (numpy supports Cyrillic paths on Windows)
    img_array = np.fromfile(image_path, np.uint8)
    if img_array.size == 0:
        raise ValueError(f"Could not load image: {image_path}")
    img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Could not decode image: {image_path}")

    # ---- Step 1: Try zxing-cpp (fast, handles all rotations automatically) ----
    try:
        results = zxingcpp.read_barcodes(
            img,
            formats=zxingcpp.BarcodeFormat.DataMatrix
        )
        if results:
            logger.debug(f"[Barcode] zxing-cpp successfully decoded {len(results)} barcodes (color)")
            return [r.bytes for r in results if r.bytes]

        # Also try grayscale — helps on low-contrast images
        gray_zx = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        results = zxingcpp.read_barcodes(
            gray_zx,
            formats=zxingcpp.BarcodeFormat.DataMatrix
        )
        if results:
            logger.debug(f"[Barcode] zxing-cpp successfully decoded {len(results)} barcodes (grayscale)")
            return [r.bytes for r in results if r.bytes]
    except Exception as exc:
        logger.warning("DataMatrix decoding failed: %s", exc)

    return []


def extract_gtin_and_raw_kiz(decoded_bytes):
    logger.debug(f"[Barcode] Extracting GTIN and KIZ from bytes")
    """
    Extracts 14-digit GTIN and returns:
      - gtin: 14-digit GTIN string
      - raw_str: full raw KIZ string (with GS1 brackets)
      - kiz_1c: KIZ formatted for 1C import: '01' + GTIN + '21' + serial
                (no brackets, no crypto tail from (91) onwards)

    Example raw:  (01)04650155778420(21)5?SOPPQKqHbp4(91)00C4(92)...
    Example 1C:   0104650155778420215?SOPPQKqHbp4
    """
    try:
        raw_str = decoded_bytes.decode('utf-8')
    except UnicodeDecodeError:
        try:
            raw_str = decoded_bytes.decode('cp1251')
        except UnicodeDecodeError:
            raw_str = decoded_bytes.decode('latin-1')

    # Look for GTIN (01 followed by 14 digits)
    gtin_match = re.search(r'01(\d{14})', raw_str)
    gtin = gtin_match.group(1) if gtin_match else ""

    if not gtin:
        # Fallback to any 14 digit sequence
        digits_match = re.search(r'\d{14}', raw_str)
        gtin = digits_match.group(0) if digits_match else ""

    # Build 1C-compatible KIZ:
    # Format: 01 + GTIN(14) + 21 + SerialNumber
    # Serial number is the part between (21) and the next GS1 qualifier (91), (93), etc.
    kiz_1c = ""
    if gtin:
        serial_match = re.search(r'(?:\(21\)|(?<!\d)21(?!\d))(.+?)(?:\(\d{2}\)|$)', raw_str)
        if serial_match:
            serial = serial_match.group(1)
            kiz_1c = "01" + gtin + "21" + serial
        else:
            # Fallback: strip all brackets from the raw string and trim at (91)
            without_crypto = re.split(r'\(91\)', raw_str)[0]
            kiz_1c = re.sub(r'[\(\)]', '', without_crypto)

    logger.debug(f"[Barcode] Extracted GTIN: {gtin}, KIZ 1C: {kiz_1c}")
    return gtin, raw_str, kiz_1c
