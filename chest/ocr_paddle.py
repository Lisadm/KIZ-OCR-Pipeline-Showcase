# ---------------------------------------------------------------------------
# chest/ocr_paddle.py
# PaddleOCR ONNX inference pipeline (detection, recognition, orientation).
# GPU via CUDA if available, fallback to CPU.
# ---------------------------------------------------------------------------

from chest.logger import logger

import os
import re
import cv2
import numpy as np
import threading

from chest.image import deblur_image
from chest.parser import _parse_text_regex

# ---------------------------------------------------------------------------
# NVIDIA CUDA DLL injection — runs once when this module is first imported.
# Ensures onnxruntime can find CUDA/cuDNN binaries installed via pip (nvidia-*).
# ---------------------------------------------------------------------------
try:
    import sys
    site_packages = next((p for p in sys.path if 'site-packages' in p), None)
    if site_packages:
        for _lib in ['cublas', 'cudnn', 'cufft', 'cuda_runtime']:
            _bin_dir = os.path.abspath(os.path.join(site_packages, 'nvidia', _lib, 'bin'))
            if os.path.exists(_bin_dir):
                if hasattr(os, 'add_dll_directory'):
                    os.add_dll_directory(_bin_dir)
                os.environ['PATH'] = _bin_dir + os.pathsep + os.environ.get('PATH', '')
except Exception as _e:
    logger.error('Failed to inject NVIDIA DLLs for ONNX:', _e)

# ---------------------------------------------------------------------------
# Global ONNX session state (lazy-initialized on first call)
# ---------------------------------------------------------------------------
_paddle_onnx_sessions: dict | None = None
_paddle_onnx_charset: list | None = None
_paddle_onnx_lock = threading.Lock()


def _init_paddle_onnx():
    """Lazy-init PaddleOCR ONNX sessions from the local models directory."""
    global _paddle_onnx_sessions, _paddle_onnx_charset
    if _paddle_onnx_sessions is not None:
        return

    with _paddle_onnx_lock:
        if _paddle_onnx_sessions is not None:
            return

        import onnxruntime as ort

        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        models_dir = os.path.join(base_dir, 'models')

        det_path     = os.path.join(models_dir, 'det.onnx')
        rec_path     = os.path.join(models_dir, 'rec.onnx')
        dict_path    = os.path.join(models_dir, 'dict.txt')
        cls_path     = os.path.join(models_dir, 'textline_ori.onnx')
        doc_ori_path = os.path.join(models_dir, 'doc_ori.onnx')

        for p in [det_path, rec_path, dict_path, cls_path, doc_ori_path]:
            if not os.path.exists(p):
                raise FileNotFoundError(f"Model file not found: {p}")

        providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
        sess_opts = ort.SessionOptions()
        sess_opts.log_severity_level = 3  # Suppress scary C++ fallback warnings
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess_opts.intra_op_num_threads = max(os.cpu_count() // 2, 2)

        det_sess     = ort.InferenceSession(det_path,     providers=providers, sess_options=sess_opts)

        # Check which provider actually loaded to inform the user nicely
        if 'CUDAExecutionProvider' not in det_sess.get_providers():
            logger.info("ℹ️ Режим работы: Совместимая видеокарта (GPU) не обнаружена. Включен стабильный режим (CPU).")
        else:
            logger.info("ℹ️ Режим работы: Активно ускорение на видеокарте (GPU).")

        rec_sess     = ort.InferenceSession(rec_path,     providers=providers, sess_options=sess_opts)
        cls_sess     = ort.InferenceSession(cls_path,     providers=providers, sess_options=sess_opts)
        doc_ori_sess = ort.InferenceSession(doc_ori_path, providers=providers, sess_options=sess_opts)

        # Load charset: blank at 0, then dict.txt chars, pad with spaces to n_classes
        rec_n_classes = rec_sess.get_outputs()[0].shape[2]
        rec_charset = [""]  # index 0 = CTC blank
        with open(dict_path, encoding='utf-8') as f:
            for line in f:
                rec_charset.append(line.rstrip('\n'))
        if len(rec_charset) < rec_n_classes:
            rec_charset += [" "] * (rec_n_classes - len(rec_charset))

        _paddle_onnx_sessions = {
            'det': det_sess, 'rec': rec_sess,
            'cls': cls_sess, 'doc_ori': doc_ori_sess,
        }
        _paddle_onnx_charset = rec_charset


# ---------------------------------------------------------------------------
# Detection helpers
# ---------------------------------------------------------------------------

def _paddle_resize_det(img: np.ndarray, target_size=960):
    """Resize for detection: round to 32, compute scale=min(ratio_h, ratio_w)."""
    h, w = img.shape[:2]
    rw, rh = w, h

    if max(rw, rh) > target_size:
        ratio = target_size / max(rh, rw)
    else:
        ratio = 1.0

    rh = max(int(round(int(rh * ratio) / 32) * 32), 32)
    rw = max(int(round(int(rw * ratio) / 32) * 32), 32)

    img_r = cv2.resize(img, (rw, rh)) if (rw, rh) != (w, h) else img

    ratio_h = rh / float(h)
    ratio_w = rw / float(w)
    scale = min(ratio_h, ratio_w)

    pad_ud = (target_size - rh) % 32
    pad_lr = (target_size - rw) % 32
    if pad_ud > 0 or pad_lr > 0:
        img_r = cv2.copyMakeBorder(img_r, 0, pad_ud, 0, pad_lr, cv2.BORDER_CONSTANT, value=[0, 0, 0])

    return img_r, scale, (pad_ud, pad_lr)


def _paddle_norm_det(img: np.ndarray):
    """Normalize image for PaddleOCR detection model."""
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_f = img_rgb.astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std  = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    img_f -= mean
    img_f /= std
    return img_f


def _paddle_unletter_box(box, scale, padding):
    """Scale detection box back to original image coordinates."""
    box_np = np.array(box, dtype=np.float32).reshape(4, 2)
    return box_np / scale


class _DBPostProcess:
    """DB (Differentiable Binarization) postprocess — matches PaddleOCR paper."""
    def __init__(self, thresh=0.3, box_thresh=0.5, max_candidates=1000, unclip_ratio=1.5, min_size=3):
        self.thresh = float(thresh)
        self.box_thresh = float(box_thresh)
        self.max_candidates = int(max_candidates)
        self.unclip_ratio = float(unclip_ratio)
        self.min_size = int(min_size)

    @staticmethod
    def _get_mini_boxes(contour):
        rect = cv2.minAreaRect(contour)
        points = cv2.boxPoints(rect)
        points = sorted(list(points), key=lambda x: x[0])
        idx1, idx4 = (0, 1) if points[1][1] > points[0][1] else (1, 0)
        idx2, idx3 = (2, 3) if points[3][1] > points[2][1] else (3, 2)
        box = np.array([points[idx1], points[idx2], points[idx3], points[idx4]], dtype=np.float32)
        return box, min(rect[1])

    @staticmethod
    def _box_score_fast(prob_map, box4):
        h, w = prob_map.shape[:2]
        box = box4.copy()
        xmin = max(0, int(np.floor(box[:, 0].min())))
        xmax = min(w - 1, int(np.ceil(box[:, 0].max())))
        ymin = max(0, int(np.floor(box[:, 1].min())))
        ymax = min(h - 1, int(np.ceil(box[:, 1].max())))
        if xmax <= xmin or ymax <= ymin:
            return 0.0
        mask = np.zeros((ymax - ymin + 1, xmax - xmin + 1), dtype=np.uint8)
        box[:, 0] -= xmin
        box[:, 1] -= ymin
        cv2.fillPoly(mask, [box.astype(np.int32)], 1)
        crop = prob_map[ymin:ymax + 1, xmin:xmax + 1]
        return float(cv2.mean(crop, mask)[0])

    def _unclip(self, box4):
        area = float(cv2.contourArea(box4.astype(np.float32)))
        peri = float(cv2.arcLength(box4.astype(np.float32), True))
        if peri < 1e-6 or area < 1e-6:
            return None
        distance = area * self.unclip_ratio / peri
        try:
            import pyclipper
            offset = pyclipper.PyclipperOffset()
            offset.AddPath(box4.tolist(), pyclipper.JT_ROUND, pyclipper.ET_CLOSEDPOLYGON)
            expanded = offset.Execute(distance)
            if not expanded:
                return None
            expanded = max(expanded, key=lambda x: cv2.contourArea(np.array(x, dtype=np.float32)))
            return np.array(expanded, dtype=np.float32).reshape(-1, 1, 2)
        except ImportError:
            # Fallback: scale the box from its center
            cx, cy = np.mean(box4, axis=0)
            return (box4 - [cx, cy]) * (1.0 + self.unclip_ratio * 0.2) + [cx, cy]

    def __call__(self, prob_map):
        h, w = prob_map.shape[:2]
        binary = (prob_map > self.thresh).astype(np.uint8) * 255
        contours, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        contours = contours[:self.max_candidates]

        boxes, scores = [], []
        for cnt in contours:
            box, sside = self._get_mini_boxes(cnt)
            if sside < self.min_size:
                continue
            score = self._box_score_fast(prob_map, box)
            if score < self.box_thresh:
                continue
            expanded = self._unclip(box)
            if expanded is None:
                continue
            box2, sside2 = self._get_mini_boxes(expanded)
            if sside2 < (self.min_size + 2):
                continue
            box2[:, 0] = np.clip(box2[:, 0], 0, w - 1)
            box2[:, 1] = np.clip(box2[:, 1], 0, h - 1)
            boxes.append(box2.astype(np.float32))
            scores.append(float(score))

        if len(boxes) == 0:
            return np.zeros((0, 4, 2), dtype=np.float32), np.zeros((0,), dtype=np.float32)
        return np.stack(boxes, axis=0), np.array(scores, dtype=np.float32)


def _paddle_detect(session, img: np.ndarray):
    logger.debug("[PaddleOCR] Running _paddle_detect (DBNet)")
    """Run detection model + DB postprocessing. Returns boxes in original image coords."""
    # Preprocess with target_size (960) to optimize speed and box connectivity
    img_resized, scale, padding = _paddle_resize_det(img, target_size=960)
    img_norm = _paddle_norm_det(img_resized)
    img_input = np.transpose(img_norm, (2, 0, 1))[np.newaxis, ...].astype(np.float32)

    # Infer
    det_out = session.run(None, {'x': img_input})[0]
    prob_map = det_out[0, 0].astype(np.float32)

    # DB postprocess — aggressive params for shoe label text (large font, sparse)
    db = _DBPostProcess(thresh=0.3, box_thresh=0.3, unclip_ratio=3.0, max_candidates=1000)
    boxes, _scores = db(prob_map)

    # Scale back to original image coordinates
    orig_boxes = [_paddle_unletter_box(b.reshape(-1).tolist(), scale, padding) for b in boxes]
    return [b for b in orig_boxes if b is not None]


def _paddle_order_points(pts):
    """Order 4 points: top-left, top-right, bottom-right, bottom-left."""
    pts = np.array(pts, dtype=np.float32).reshape(4, 2)
    s = pts[np.argsort(pts[:, 1])]
    top = s[:2][np.argsort(s[:2, 0])]
    bot = s[2:][np.argsort(s[2:, 0])]
    return np.array([top[0], top[1], bot[1], bot[0]], dtype=np.float32)


def _paddle_crop_warp(img: np.ndarray, quad, pad=10):
    """Perspective-correct crop of text region from image."""
    h, w = img.shape[:2]
    quad = quad.copy()
    quad[:, 0] = np.clip(quad[:, 0], 0, w - 1)
    quad[:, 1] = np.clip(quad[:, 1], 0, h - 1)
    quad = _paddle_order_points(quad)

    tl, tr, br, bl = quad
    wa, wb = np.linalg.norm(br - bl), np.linalg.norm(tr - tl)
    ha, hb = np.linalg.norm(tr - br), np.linalg.norm(tl - bl)
    ow = int(max(wa, wb)) + 2 * pad
    oh = int(max(ha, hb)) + 2 * pad
    if ow < 3 or oh < 3:
        return None

    dst = np.array([
        [pad, pad], [ow - pad - 1, pad],
        [ow - pad - 1, oh - pad - 1], [pad, oh - pad - 1],
    ], dtype=np.float32)

    M = cv2.getPerspectiveTransform(quad, dst)
    return cv2.warpPerspective(img, M, (ow, oh), flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_REPLICATE)


def _paddle_preprocess_rec(img_orig: np.ndarray, quad):
    """Crop + warp + resize to REC input [1, 3, 48, W]."""
    crop = _paddle_crop_warp(img_orig, quad)
    if crop is None:
        return None

    # If crop is taller than wide, it might be vertical text — rotate 90° CW
    h, w = crop.shape[:2]
    if h > w * 1.5:
        crop = cv2.rotate(crop, cv2.ROTATE_90_CLOCKWISE)
        h, w = crop.shape[:2]

    # Convert BGR->RGB, resize H=48 maintaining aspect ratio
    crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    target_h = 48
    target_w = max(int(w * target_h / h), 4)

    from PIL import Image
    pil_img = Image.fromarray(crop_rgb)
    pil_resized = pil_img.resize((target_w, target_h), Image.BILINEAR)
    arr = np.array(pil_resized, dtype=np.float32) / 255.0

    # Normalize to [-1, 1]
    arr = (arr - 0.5) / 0.5
    arr_chw = np.transpose(arr, (2, 0, 1))
    return np.expand_dims(arr_chw, axis=0).astype(np.float32)


def _paddle_ctc_decode(output, rec_charset):
    """CTC greedy decode. blank_id=0, charset[i] maps directly to character."""
    if output.ndim == 3:
        output = output[0]
    ids = np.argmax(output, axis=1).tolist()
    out, prev = [], None
    for i in ids:
        if i != prev and i != 0:  # 0 is blank
            if 0 < i < len(rec_charset):
                out.append(rec_charset[i])
        prev = i
    return ''.join(out)


def _paddle_read_raw_text(img: np.ndarray, sessions, rec_charset):
    logger.debug("[PaddleOCR] Starting text line recognition loop")
    """Read text from image using PaddleOCR ONNX without cropping, with textline orientation."""
    boxes = _paddle_detect(sessions['det'], img)
    boxes = sorted(boxes, key=lambda b: (float(np.min(b[:, 1])), float(np.min(b[:, 0]))))

    texts = []
    line_details = []
    for box in boxes:
        # Preprocess box for recognition
        rec_in = _paddle_preprocess_rec(img, box)
        if rec_in is None:
            continue

        # Extract the box directly for CLS model (requires 160x80 crop)
        crop_for_cls = _paddle_crop_warp(img, box)
        h, w = crop_for_cls.shape[:2]
        if h > w * 1.5:
            crop_for_cls = cv2.rotate(crop_for_cls, cv2.ROTATE_90_CLOCKWISE)

        # Resize to 160x80 for textline_ori.onnx
        crop_cls = cv2.resize(crop_for_cls, (160, 80))
        crop_cls_rgb = cv2.cvtColor(crop_cls, cv2.COLOR_BGR2RGB)
        arr = np.array(crop_cls_rgb, dtype=np.float32) / 255.0
        arr = (arr - 0.5) / 0.5
        arr_chw = np.transpose(arr, (2, 0, 1))
        cls_in = np.expand_dims(arr_chw, axis=0).astype(np.float32)

        # Check orientation
        cls_out = sessions['cls'].run(None, {'x': cls_in})[0]
        cls_idx = int(np.argmax(cls_out[0]))
        if cls_idx == 1:
            # Upside down, flip the already preprocessed rec tensor
            rec_in = np.flip(rec_in, axis=(2, 3))

        rec_out = sessions['rec'].run(None, {'x': rec_in})[0]
        text = _paddle_ctc_decode(rec_out, rec_charset).strip()
        if text:
            texts.append(text)
            line_details.append({
                'text': text,
                'box': box,
                'cls_idx': cls_idx
            })

    logger.debug(f"[PaddleOCR] Recognized {len(texts)} text lines")
    return '\n'.join(texts), line_details


def _paddle_score_result(parsed, raw_text: str) -> int:
    """Score PaddleOCR orientation without using an LLM."""
    score = 0
    if parsed.get('article'):
        score += 80
    if parsed.get('size'):
        score += 30
    if parsed.get('color'):
        score += 30
    score += min(len(re.findall(r'[A-Za-zА-Яа-яЁё0-9]', raw_text)), 80)
    score += raw_text.count('\n') * 2
    return score


def _paddle_get_image_rotation(img: np.ndarray, session) -> tuple:
    """Uses PaddleOCR doc_ori model to detect image rotation."""
    h, w = img.shape[:2]
    m = max(h, w)
    img_sq = np.zeros((m, m, 3), dtype=np.uint8)
    img_sq[(m-h)//2:(m-h)//2+h, (m-w)//2:(m-w)//2+w] = img

    img_rgb = cv2.cvtColor(img_sq, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img_rgb, (224, 224))
    img_f = img_resized.astype(np.float32) / 255.0
    img_f -= np.array([0.485, 0.456, 0.406], dtype=np.float32)
    img_f /= np.array([0.229, 0.224, 0.225], dtype=np.float32)

    img_input = np.transpose(img_f, (2, 0, 1))[np.newaxis, ...].astype(np.float32)
    out = session.run(None, {'x': img_input})[0]
    cls_idx = int(np.argmax(out[0]))

    # 0: 0°, 1: 90° CW, 2: 180°, 3: 270° CW
    # Apply counter-rotation to fix
    mapping = {
        0: (None, '0'),
        1: (cv2.ROTATE_90_COUNTERCLOCKWISE, '270cw (fixed from 90cw)'),
        2: (cv2.ROTATE_180, '180'),
        3: (cv2.ROTATE_90_CLOCKWISE, '90cw (fixed from 270cw)'),
    }
    return mapping.get(cls_idx, (None, '0'))


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def parse_text_paddle_onnx(image_path):
    logger.debug(f"[PaddleOCR] Starting full pipeline for {image_path}")
    """
    PaddleOCR ONNX pipeline.
    Downscales image to max 1536px, runs deblurring, and extracts details.
    Returns {article, size, size_mfg, color, name, conf_*, raw_text, rotation}.
    """
    _init_paddle_onnx()
    sessions = _paddle_onnx_sessions
    rec_charset = _paddle_onnx_charset

    # Load image (Cyrillic-safe, BGR uint8)
    img = cv2.imdecode(np.fromfile(image_path, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Could not load image: {image_path}")

    # Auto-rotate image if it is rotated
    rotation_name = '0'
    try:
        rot_code, rot_name = _paddle_get_image_rotation(img, sessions['doc_ori'])
        if rot_code is not None:
            logger.debug(f"[PaddleOCR] doc_ori detected rotation: {rot_name}, applying rotation")
            img = cv2.rotate(img, rot_code)
            rotation_name = rot_name
    except Exception as e:
        logger.error(f"[WARNING] Failed to run doc_ori auto-rotation: {e}")

    # Bypassed smart_crop_stickers to prevent overcropping text on shadowed or low-contrast boxes.
    # img = smart_crop_stickers(img)

    # Calculate blurriness
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    # ---- Deblur / defocus restoration ONLY if slightly blurry ----
    # Images with var < 40 are fast-tracked to Gemini anyway,
    # but for intermediate var (40 to 80), sharpening helps.
    # For very sharp images (var > 80), sharpening introduces ringing artifacts.
    logger.debug(f"[PaddleOCR] Image Laplacian variance: {lap_var:.1f}")
    if lap_var < 80:
        img = deblur_image(img)

    # Orientation is now handled at the full-image level by doc_ori
    logger.debug("[PaddleOCR] Running DBNet detection and SVTR recognition")
    raw_text, line_details = _paddle_read_raw_text(img, sessions, rec_charset)
    parsed = _parse_text_regex(raw_text, line_details)

    return {
        'article':      parsed.get('article', ''),
        'size':         parsed.get('size', ''),
        'size_mfg':     parsed.get('size_mfg', ''),
        'color':        parsed.get('color', ''),
        'name':         parsed.get('name', ''),
        'conf_article': parsed.get('conf_article', 1.0),
        'conf_size':    parsed.get('conf_size', 1.0),
        'conf_color':   parsed.get('conf_color', 1.0),
        'conf_name':    parsed.get('conf_name', 1.0),
        'raw_text':     raw_text,
        'rotation':     rotation_name,
    }
