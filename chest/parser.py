# ---------------------------------------------------------------------------
# chest/parser.py
# Structural regex parser for Russian shoe labels.
# Extracts: article, size (CZ sticker), size_mfg (manufacturer sticker),
#           color, and product name.
# ---------------------------------------------------------------------------

from chest.logger import logger

import re


def _clean_size(size_str: str) -> str:
    """Accept single size 35-46, reject ranges like '35-46'."""
    if not size_str:
        return ''
    s = size_str.strip()
    # Try to find a single number in 35-46 range
    nums = re.findall(r'\b(3[5-9]|4[0-6])\b', s)
    if nums:
        return nums[0]
    return ''


def _normalize_color(color_str: str) -> str:
    """Normalize color to canonical Russian form."""
    if not color_str:
        return ''
    c = color_str.strip().lower()
    # English → Russian
    mapping = {
        'brown': 'коричневый', 'coriaceous': 'коричневый',
        'black': 'черный', 'white': 'белый', 'blue': 'синий',
        'red': 'красный', 'green': 'зеленый', 'gray': 'серый', 'grey': 'серый',
        'yellow': 'желтый', 'beige': 'бежевый', 'pink': 'розовый',
        'orange': 'оранжевый',
    }
    if c in mapping:
        return mapping[c]
    # Already Russian — return as-is
    if c in ['коричневый', 'черный', 'белый', 'синий', 'красный', 'зеленый',
             'серый', 'желтый', 'бежевый', 'розовый', 'фиолетовый', 'оранжевый', 'голубой']:
        return c
    return c


def clean_extracted_article(article_str):
    logger.debug(f"[Parser] clean_extracted_article input: {article_str}")
    """Normalize and clean OCR-extracted article codes."""
    if not article_str:
        return ""
    art = article_str.strip()
    # Strip non-alphanumeric from start/end
    art = re.sub(r'^[^a-zA-Z0-9а-яА-Я]+', '', art)
    art = re.sub(r'[^a-zA-Z0-9а-яА-Я]+$', '', art)

    # Strip any leading 'A' or 'a' or 'А' or 'а' (Russian) prepended to anything
    art = re.sub(r'^[AaАа][\s\-._]*(?=(?:ND|VD|QS|nd|vd|qs)\b|[a-zA-Z]{1,2}\d|\d)', '', art, flags=re.I)

    # Clean other prepended noise letters before ND- (e.g. KND-, PND-, END-, VD-, xND-, PAND-)
    art = re.sub(r'^[a-zA-Zа-яА-Я]+(?=ND-|nd-|Nd-)', '', art, flags=re.I)
    art = re.sub(r'^(ND|nd|Nd)(?=\d)', r'\1-', art, flags=re.I)

    # Replace VD- with ND-
    art = re.sub(r'^VD-', 'ND-', art, flags=re.I)
    art = re.sub(r'^vd-', 'nd-', art, flags=re.I)

    # Fix common OCR confusion: Q misread as 0
    # e.g. "0S664-F267-4" -> "QS664-F267-4", "05664-F267-4" -> "QS664-F267-4"
    art = re.sub(r'^0S(?=\d{3})', 'QS', art)
    art = re.sub(r'^05(?=664|716|383|510|810)', 'QS', art)

    # Clean QS-related prefixes
    art = re.sub(r'^[qQ]5(?=\d)', 'QS', art)
    art = re.sub(r'^[qQ](?=664|s664|S664)', 'QS', art)
    art = re.sub(r'^[qQ]5(?=664)', 'QS', art)
    art = re.sub(r'^[sS](?=664|716|383|510|810)', 'QS', art)
    # Ensure no double S like QSS
    art = re.sub(r'^QS[sS]', 'QS', art, flags=re.I)

    # Standardize hyphens (replace double hyphens with single)
    art = re.sub(r'-+', '-', art)

    # Insert hyphens in standard QS suffixes (e.g. QS716-G2084 -> QS716-G208-4)
    art = re.sub(r'^([qQ][sS]-?\d{3}-[A-Z]\d{3})(\d)$', r'\1-\2', art)
    art = re.sub(r'^([qQ][sS]-?\d{3}-[A-Z]\d{2})(\d{2})$', r'\1-\2', art)

    return art


def clean_product_name(name_str, article_str=None):
    """Remove article codes and alphanumeric noise from product names."""
    if not name_str:
        return ""
    name = str(name_str).strip()

    # If we have an article, remove it first
    if article_str:
        name = name.replace(article_str, "")
        # Also try replacing without hyphens
        art_no_dash = article_str.replace("-", "")
        if art_no_dash:
            name = name.replace(art_no_dash, "")

    # Remove alphanumeric codes (words containing both letters/digits or dashes)
    # e.g. QS664-F267-4, ND-73-1-2785, 05716-02084, 1860-3-2
    words = name.split()
    clean_words = []
    for w in words:
        # If it looks like an article code, skip it
        if re.match(r'^[a-zA-Zа-яА-Я0-9]*\d+[a-zA-Zа-яА-Я0-9]*-[a-zA-Zа-яА-Я0-9\-]*$', w):
            continue
        if re.match(r'^[A-Za-z]+\d+.*$', w):
            continue
        if re.match(r'^\d{3,}-\d+.*$', w):
            continue
        # If it's a completely uppercase English word (like ND, QS)
        if re.match(r'^[A-Z]{2,5}$', w):
            continue
        clean_words.append(w)

    name = " ".join(clean_words)
    name = re.sub(r'^[^\wа-яА-Яa-zA-Z]+', '', name).strip()
    name = re.sub(r'[^\wа-яА-Яa-zA-Z]+$', '', name).strip()
    return name


def _clean_article_by_layout(art_text, art_box, art_cls_idx, line_details):
    import numpy as np
    logger.debug(f"[Parser] _clean_article_by_layout input: {art_text}")
    """
    Strips leading noise characters from article based on geometric alignment
    with adjacent label lines (size/color/shoe-type lines act as reference anchors).
    """
    if not art_text:
        return ""

    xs = art_box[:, 0]
    ys = art_box[:, 1]
    art_x_min, art_x_max = np.min(xs), np.max(xs)
    art_y_min, art_y_max = np.min(ys), np.max(ys)
    is_vertical = (art_y_max - art_y_min) > (art_x_max - art_x_min)

    ref_lines = []
    for line in line_details:
        box = line['box']
        text = line['text']
        if np.array_equal(box, art_box):
            continue

        t_low = text.lower()
        has_size = bool(re.search(r'\b(3[4-9]|4[0-6])\b', text))
        has_gender_shoe = any(w in t_low for w in [
            'женские', 'мужские', 'детские', 'обувь', 'туфли', 'кроссовки',
            'ботинки', 'сапоги', 'полуботинки', 'цвет', 'размер',
            'черный', 'белый', 'коричневый', 'серый', 'синий', 'красный',
        ])
        is_article_like = '-' in text and any(c.isdigit() for c in text)

        if (has_size or has_gender_shoe) and not is_article_like:
            box_xs = box[:, 0]
            box_ys = box[:, 1]
            box_x_min, box_x_max = np.min(box_xs), np.max(box_xs)
            box_y_min, box_y_max = np.min(box_ys), np.max(box_ys)

            box_is_vertical = (box_y_max - box_y_min) > (box_x_max - box_x_min)
            if box_is_vertical == is_vertical:
                if is_vertical:
                    x_dist = min(abs(box_x_min - art_x_max), abs(art_x_min - box_x_max))
                    overlap_y = min(art_y_max, box_y_max) - max(art_y_min, box_y_min)
                    box_height = box_y_max - box_y_min
                    if x_dist < 300 and overlap_y > 0.2 * box_height:
                        ref_lines.append(line)
                else:
                    y_dist = min(abs(box_y_min - art_y_max), abs(art_y_min - box_y_max))
                    overlap_x = min(art_x_max, box_x_max) - max(art_x_min, box_x_min)
                    box_width = box_x_max - box_x_min
                    if y_dist < 300 and overlap_x > 0.2 * box_width:
                        ref_lines.append(line)

    if not ref_lines:
        return art_text

    ref_starts = []
    for line in ref_lines:
        box = line['box']
        cls_idx = line['cls_idx']
        if is_vertical:
            start_coord = np.max(box[:, 1]) if cls_idx == 0 else np.min(box[:, 1])
        else:
            start_coord = np.min(box[:, 0]) if cls_idx == 0 else np.max(box[:, 0])
        ref_starts.append(start_coord)

    align_start = np.mean(ref_starts)

    if is_vertical:
        art_start = np.max(art_box[:, 1]) if art_cls_idx == 0 else np.min(art_box[:, 1])
    else:
        art_start = np.min(art_box[:, 0]) if art_cls_idx == 0 else np.max(art_box[:, 0])

    if is_vertical:
        use_min_start = (art_cls_idx == 1)
    else:
        use_min_start = (art_cls_idx == 0)

    if use_min_start:
        phys_dist = align_start - art_start
        is_earlier = art_start < align_start - 2.0
    else:
        phys_dist = art_start - align_start
        is_earlier = art_start > align_start + 2.0

    if is_earlier and phys_dist > 2.0:
        first_char = art_text[0].upper()
        if first_char not in ('N', 'V', 'Q'):
            art_len_pixels = art_y_max - art_y_min if is_vertical else art_x_max - art_x_min
            char_width = art_len_pixels / len(art_text)
            num_strip = int(round(phys_dist / char_width))
            num_strip = max(num_strip, 1)
            num_strip = min(num_strip, 4)
            stripped = art_text[num_strip:]
            # Validate result: a real article always starts with a letter.
            # If stripping produces something starting with a digit, the bbox
            # alignment was off (common on 90°-rotated images) — reject the strip.
            if not stripped or stripped[0].isdigit():
                logger.info(f"[Layout Cleanup] REJECTED strip of '{art_text}' -> '{stripped}' starts with digit")
                return art_text
            logger.info(f"[Layout Cleanup] Stripping {num_strip} chars from '{art_text}' -> '{stripped}' (phys_dist={phys_dist:.1f}px)")
            return stripped

    return art_text


def _parse_text_regex(raw_text, line_details=None):
    logger.debug("[Parser] Starting _parse_text_regex")
    """
    Structural parser exploiting the fixed layout of Russian shoe labels.

    Layout (top to bottom in the image, same order in raw OCR text):
    ┌─────────────────────────────────────────────────────┐
    │ MANUFACTURER STICKER (table layout)                 │
    │  [SIZE]  │ Торговая марка │ BRAND                   │
    │          │ Модель         │ ARTICLE                  │
    │  Цвет    │ КОР                                       │
    │  ...                                                │
    ├─────────────────────────────────────────────────────┤
    │ CZ STICKER (white rounded)                          │
    │  ARTICLE  NAME  COLOR           ← header line       │
    │  Изготовитель: ...                                  │
    │  (01)GTIN...                                        │
    └─────────────────────────────────────────────────────┘

    Strategy:
    1. Find the CZ sticker "header line": a line containing a hyphenated
       article code AND a shoe-type word on the SAME line. This is the
       boundary between the two stickers.
    2. Everything BEFORE this line = manufacturer section.
    3. Parse manufacturer section: size_mfg = first isolated 34-46 number.
    4. Parse CZ header line directly:
       - article = first hyphenated token
       - name    = shoe-type word + following gender/style word
       - color   = last recognisable color word on the line
    5. Fallback to full-text regex for any field that wasn't found.
    """
    # ------------------------------------------------------------------ #
    # Constants                                                            #
    # ------------------------------------------------------------------ #
    SHOE_TYPES = [
        'полуботинки', 'ботинки', 'кроссовки', 'туфли', 'сапоги',
        'кеды', 'сандалии', 'пантолеты', 'мокасины', 'слипоны', 'сникеры',
        'угги', 'шлепанцы', 'балетки', 'лоферы',
    ]
    GENDER_WORDS = [
        'женские', 'мужские', 'детские', 'женская', 'мужская', 'детская',
        'для девочек', 'для мальчиков', 'повседневные', 'спортивные', 'домашние',
    ]
    COLOR_STEMS = [
        ('коричнев', 'коричневый'), ('черн',    'черный'),
        ('чёрн',    'черный'),      ('бел',      'белый'),
        ('син',     'синий'),       ('красн',    'красный'),
        ('зелен',   'зеленый'),     ('зелён',    'зеленый'),
        ('сер',     'серый'),       ('желт',     'желтый'),
        ('жёлт',    'желтый'),      ('бежев',    'бежевый'),
        ('розов',   'розовый'),     ('фиолет',   'фиолетовый'),
        ('оранж',   'оранжевый'),   ('голуб',    'голубой'),
        ('натур',   'натуральный'), ('беж',      'бежевый'),
        ('кор',     'коричневый'),  ('чер',      'черный'),
        ('молочн',   'молочный'),    ('серебр',   'серебряный'),
        ('золот',    'золотой'),     ('бордо',    'бордовый'),
        ('хаки',     'хаки'),
    ]
    ARTICLE_RE = re.compile(
        r'\b([A-ZА-Я0-9]{1,5}-?\d{1,5}(?:-[A-Za-zА-Яа-я0-9]+){1,8})\b', re.I
    )
    SIZE_RE = re.compile(r'(?<![\d\-])\b(3[4-9]|4[0-6])\b(?![\d\-])')

    def _find_color(text):
        tl = text.lower()
        for stem, normalized in COLOR_STEMS:
            if stem in tl:
                return normalized
        return ''

    # ------------------------------------------------------------------ #
    # Step 1 — split into manufacturer vs CZ sections                     #
    # ------------------------------------------------------------------ #
    lines = raw_text.split('\n')
    cz_header_idx = None
    cz_line = ''

    for i, line in enumerate(lines):
        ll = line.lower()
        has_article = bool(ARTICLE_RE.search(line))
        has_shoe    = any(t in ll for t in SHOE_TYPES)

        # Primary: article + shoe type on same line (most reliable)
        if has_article and has_shoe:
            logger.debug(f"[Parser] Found primary CZ header line at index {i}: {line}")
            cz_header_idx = i
            cz_line = line
            break

        # Secondary: shoe type alone is already a strong CZ sticker marker.
        # Check adjacent lines ±1 for the article code.
        if has_shoe and not cz_header_idx:
            logger.debug(f"[Parser] Found secondary CZ header line (shoe type only) at index {i}: {line}")
            cz_header_idx = i
            cz_line = line
            # Try to grab article from adjacent lines if not on this one
            for adj in [i - 1, i + 1]:
                if 0 <= adj < len(lines) and ARTICLE_RE.search(lines[adj]):
                    # Merge lines to form a combined header
                    cz_line = lines[adj] + ' ' + line if adj < i else line + ' ' + lines[adj]
                    break
            # Don't break yet — keep searching for a better match with article on same line

    mfg_text = '\n'.join(lines[:cz_header_idx]) if cz_header_idx is not None else raw_text
    cz_text  = '\n'.join(lines[cz_header_idx:]) if cz_header_idx is not None else ''

    # ------------------------------------------------------------------ #
    # Step 2 — manufacturer sticker: size_mfg                             #
    # First isolated size number in the manufacturer section              #
    # ------------------------------------------------------------------ #
    size_mfg = ''
    m_sz = SIZE_RE.search(mfg_text)
    if m_sz:
        size_mfg = m_sz.group(1)

    # ------------------------------------------------------------------ #
    # Step 3 — CZ header line: article, name, color, size                 #
    # ------------------------------------------------------------------ #
    article = ''
    name    = ''
    color   = ''
    size    = ''

    if cz_line:
        # --- Article: first hyphenated token on the CZ header line ---
        art_m = ARTICLE_RE.search(cz_line)
        if art_m:
            article = art_m.group(1)

        # --- Name: shoe-type word + optional following gender word ---
        cz_ll = cz_line.lower()
        for st in SHOE_TYPES:
            if st in cz_ll:
                # Grab "туфли женские" etc. from the original-case line
                st_start = cz_ll.index(st)
                name_raw = cz_line[st_start:].strip()
                # Take up to 4 words (covers "туфли женские повседневные")
                name_tokens = name_raw.split()[:4]
                # Stop at a token that looks like a color stem
                name_parts = []
                for tok in name_tokens:
                    if any(tok.lower().startswith(stem) for stem, _ in COLOR_STEMS):
                        break
                    name_parts.append(tok)
                name = ' '.join(name_parts).strip()
                break

        # --- Color: scan CZ header line for color stems ---
        color = _find_color(cz_line)

        # --- Size on CZ line: any isolated 34-46 NOT inside the article ---
        # Remove the article token first to avoid false hits
        cz_no_art = cz_line.replace(article, '', 1) if article else cz_line
        sz_cz = SIZE_RE.search(cz_no_art)
        if sz_cz:
            size = sz_cz.group(1)

    # ------------------------------------------------------------------ #
    # Step 4 — fallback to full-text search for any missing field         #
    # ------------------------------------------------------------------ #
    if not article:
        matches = ARTICLE_RE.findall(raw_text)
        if matches:
            article = max(matches, key=len)

    # If we have distinct sections, restrict fallback searches to their respective sections
    fallback_cz_text  = cz_text  if (cz_header_idx is not None and cz_text)  else raw_text
    fallback_mfg_text = mfg_text if (cz_header_idx is not None and mfg_text) else raw_text

    if not size:
        # First try strict isolated-number search, then fall back to simple \b pattern in CZ section
        sz_all = list(SIZE_RE.finditer(fallback_cz_text))
        if sz_all:
            size = sz_all[-1].group(1)
        else:
            # Simple fallback — catches sizes not perfectly isolated (e.g. "42." or "42,")
            sz_m = re.search(r'\b(3[4-9]|4[0-6])\b', fallback_cz_text)
            if sz_m:
                size = sz_m.group(1)

    if not size_mfg:
        # Search only in Manufacturer section
        sz_all = list(SIZE_RE.finditer(fallback_mfg_text))
        if sz_all:
            size_mfg = sz_all[0].group(1)
        else:
            sz_m = re.search(r'\b(3[4-9]|4[0-6])\b', fallback_mfg_text)
            if sz_m:
                size_mfg = sz_m.group(1)

    if not color:
        color = _find_color(raw_text)

    if not name:
        # Scan all lines
        for line in lines:
            ll = line.lower()
            for st in SHOE_TYPES:
                if st in ll:
                    name = line.strip()
                    if article and article in name:
                        name = name.replace(article, '').strip()
                    name = re.sub(r'^[^\wа-яА-Яa-zA-Z]+', '', name).strip()
                    # Try to append next line if it's a gender word
                    idx = lines.index(line)
                    if idx + 1 < len(lines):
                        nxt = lines[idx + 1].strip()
                        if any(w in nxt.lower() for w in GENDER_WORDS) and len(nxt) < 30:
                            name += ' ' + nxt
                    break
            if name:
                break

    if article and line_details:
        for line in line_details:
            if article in line['text']:
                cleaned = _clean_article_by_layout(article, line['box'], line['cls_idx'], line_details)
                article = cleaned
                break

    if article:
        article = clean_extracted_article(article)

    # Clean name: remove exact article or other article-like codes
    if name:
        name = clean_product_name(name, article)

    logger.debug(f"[Parser] Extraction complete: art={article}, size_cz={size}, size_mfg={size_mfg}, color={color}, name={name}")
    return {
        'article':      article,
        'size':         size,
        'size_mfg':     size_mfg,
        'color':        color,
        'name':         name,
        'conf_article': 1.0,
        'conf_size':    1.0,
        'conf_color':   1.0,
        'conf_name':    1.0,
        'raw_text':     raw_text,
    }
