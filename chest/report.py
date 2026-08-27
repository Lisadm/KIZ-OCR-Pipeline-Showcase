# ---------------------------------------------------------------------------
# chest/report.py
# Excel statistics sheet generation and GTIN-based consensus healing.
# ---------------------------------------------------------------------------

from chest.logger import logger

from chest.parser import clean_extracted_article, clean_product_name


def add_statistics_sheet(wb, rows_data, is_server_rows=False):
    logger.debug(f"[Report] Adding statistics sheet for {len(rows_data)} rows")
    """
    Adds a formatted, premium statistics sheet to the openpyxl workbook
    summarizing shoe counts by article and size.

    Args:
        wb: openpyxl Workbook object.
        rows_data: list of row dicts (is_server_rows=False) or ORM objects (is_server_rows=True).
        is_server_rows: if True, access fields via attribute (r.article), else via dict (r['article']).
    """
    import openpyxl
    from collections import defaultdict

    ws_stats = wb.create_sheet(title="Статистика")
    ws_stats.views.sheetView[0].showGridLines = True

    # Extract and clean data
    counts = defaultdict(int)
    all_sizes = set()
    all_articles = set()

    for r in rows_data:
        if is_server_rows:
            article = str(r.article or "").strip()
            size = str(r.size or "").strip()
        else:
            article = str(r.get("article", "")).strip()
            size = str(r.get("size", "")).strip()

        article = clean_extracted_article(article)
        if not article:
            article = "Не определен"
        if not size:
            size = "Не определен"

        counts[(article, size)] += 1
        all_articles.add(article)
        if size != "Не определен":
            all_sizes.add(size)

    # Sort sizes numerically (e.g. 35, 36, ... 46)
    def parse_size_num(s):
        try:
            return float(s.replace(",", "."))
        except ValueError:
            return 999  # Put non-numeric/empty sizes at the end

    sorted_sizes = sorted(list(all_sizes), key=parse_size_num)
    # Include "Не определен" at the end if present
    has_empty_size = any(
        not (str(r.size or "").strip() if is_server_rows else str(r.get("size", "")).strip())
        for r in rows_data
    )
    if has_empty_size:
        sorted_sizes.append("Не определен")

    sorted_articles = sorted(list(all_articles))
    if "Не определен" in sorted_articles:
        sorted_articles.remove("Не определен")
        sorted_articles.append("Не определен")

    # --- STYLES ---
    header_font   = openpyxl.styles.Font(name="Calibri", size=11, bold=True, color="FFFFFF")
    header_fill   = openpyxl.styles.PatternFill(start_color="2F4F8F", end_color="2F4F8F", fill_type="solid")
    title_font    = openpyxl.styles.Font(name="Calibri", size=14, bold=True, color="1F385C")
    sub_title_font = openpyxl.styles.Font(name="Calibri", size=11, italic=True, color="555555")
    bold_font     = openpyxl.styles.Font(name="Calibri", size=11, bold=True)
    regular_font  = openpyxl.styles.Font(name="Calibri", size=11)
    total_fill    = openpyxl.styles.PatternFill(start_color="E6EEF8", end_color="E6EEF8", fill_type="solid")
    thin_border   = openpyxl.styles.Border(
        left=openpyxl.styles.Side(style='thin', color='CCCCCC'),
        right=openpyxl.styles.Side(style='thin', color='CCCCCC'),
        top=openpyxl.styles.Side(style='thin', color='CCCCCC'),
        bottom=openpyxl.styles.Side(style='thin', color='CCCCCC'),
    )
    double_bottom = openpyxl.styles.Border(
        top=openpyxl.styles.Side(style='thin', color='1F385C'),
        bottom=openpyxl.styles.Side(style='double', color='1F385C'),
    )

    # Title Block
    ws_stats.cell(row=2, column=2, value="СВОДНЫЙ ОТЧЕТ ПО АРТИКУЛАМ И РАЗМЕРАМ").font = title_font
    ws_stats.cell(row=3, column=2, value="Количество пар обуви по каждому артикулу и размеру").font = sub_title_font

    # Pivot Table (starts at row 5, col 2)
    start_row = 5
    start_col = 2

    # Headers: Article, [Sizes...], Total
    ws_stats.cell(row=start_row, column=start_col, value="Артикул").font = header_font
    ws_stats.cell(row=start_row, column=start_col).fill = header_fill
    ws_stats.cell(row=start_row, column=start_col).alignment = openpyxl.styles.Alignment(horizontal="left")

    for i, size in enumerate(sorted_sizes, 1):
        cell = ws_stats.cell(row=start_row, column=start_col + i, value=size)
        cell.font = header_font
        cell.fill = header_fill
        cell.alignment = openpyxl.styles.Alignment(horizontal="center")

    total_col_idx = start_col + len(sorted_sizes) + 1
    cell = ws_stats.cell(row=start_row, column=total_col_idx, value="Итого")
    cell.font = header_font
    cell.fill = header_fill
    cell.alignment = openpyxl.styles.Alignment(horizontal="center")

    # Data rows
    current_row = start_row + 1
    col_totals = defaultdict(int)

    for art in sorted_articles:
        ws_stats.cell(row=current_row, column=start_col, value=art).font = bold_font
        ws_stats.cell(row=current_row, column=start_col).border = thin_border

        row_total = 0
        for j, size in enumerate(sorted_sizes, 1):
            qty = counts.get((art, size), 0)
            cell = ws_stats.cell(row=current_row, column=start_col + j)
            if qty > 0:
                cell.value = qty
                row_total += qty
                col_totals[size] += qty
            cell.font = regular_font
            cell.alignment = openpyxl.styles.Alignment(horizontal="center")
            cell.border = thin_border

        t_cell = ws_stats.cell(row=current_row, column=total_col_idx, value=row_total)
        t_cell.font = bold_font
        t_cell.alignment = openpyxl.styles.Alignment(horizontal="center")
        t_cell.fill = total_fill
        t_cell.border = thin_border

        current_row += 1

    # Grand total row
    ws_stats.cell(row=current_row, column=start_col, value="Итого").font = bold_font
    ws_stats.cell(row=current_row, column=start_col).fill = total_fill
    ws_stats.cell(row=current_row, column=start_col).border = double_bottom

    grand_total = 0
    for j, size in enumerate(sorted_sizes, 1):
        qty = col_totals[size]
        cell = ws_stats.cell(row=current_row, column=start_col + j)
        if qty > 0:
            cell.value = qty
            grand_total += qty
        cell.font = bold_font
        cell.fill = total_fill
        cell.alignment = openpyxl.styles.Alignment(horizontal="center")
        cell.border = double_bottom

    gt_cell = ws_stats.cell(row=current_row, column=total_col_idx, value=grand_total)
    gt_cell.font = bold_font
    gt_cell.fill = total_fill
    gt_cell.alignment = openpyxl.styles.Alignment(horizontal="center")
    gt_cell.border = double_bottom

    # Flat List below pivot (separated by 4 blank rows)
    flat_start_row = current_row + 4
    ws_stats.cell(row=flat_start_row - 1, column=2, value="Детализированный список").font = bold_font

    flat_headers = ["Артикул", "Размер", "Количество, шт."]
    for idx, fh in enumerate(flat_headers):
        cell = ws_stats.cell(row=flat_start_row, column=start_col + idx, value=fh)
        cell.font = header_font
        cell.fill = header_fill
        cell.alignment = openpyxl.styles.Alignment(horizontal="left" if idx == 0 else "center")

    flat_row = flat_start_row + 1
    flat_data = [
        (art, size, qty)
        for (art, size), qty in sorted(
            counts.items(), key=lambda x: (x[0][0], parse_size_num(x[0][1]))
        )
    ]

    start_merge_row = flat_row
    prev_art = None

    for idx, (art, size, qty) in enumerate(flat_data):
        cell_art = ws_stats.cell(row=flat_row, column=start_col, value=art)
        cell_art.font = regular_font
        cell_art.border = thin_border
        cell_art.alignment = openpyxl.styles.Alignment(vertical="center")

        cell_sz = ws_stats.cell(row=flat_row, column=start_col + 1, value=size)
        cell_sz.font = regular_font
        cell_sz.alignment = openpyxl.styles.Alignment(horizontal="center")
        cell_sz.border = thin_border

        cell_qty = ws_stats.cell(row=flat_row, column=start_col + 2, value=qty)
        cell_qty.font = regular_font
        cell_qty.alignment = openpyxl.styles.Alignment(horizontal="center")
        cell_qty.border = thin_border

        if prev_art is not None and art != prev_art:
            if flat_row - 1 > start_merge_row:
                ws_stats.merge_cells(
                    start_row=start_merge_row, start_column=start_col,
                    end_row=flat_row - 1, end_column=start_col,
                )
            start_merge_row = flat_row

        prev_art = art
        flat_row += 1

    if prev_art is not None and flat_row - 1 > start_merge_row:
        ws_stats.merge_cells(
            start_row=start_merge_row, start_column=start_col,
            end_row=flat_row - 1, end_column=start_col,
        )

    # Auto-adjust column widths
    for col in ws_stats.columns:
        col_letter = openpyxl.utils.get_column_letter(col[0].column)
        if col[0].column < start_col:
            ws_stats.column_dimensions[col_letter].width = 3
            continue
        max_len = max((len(str(cell.value or "")) for cell in col), default=0)
        ws_stats.column_dimensions[col_letter].width = max(max_len + 4, 10)


def apply_gtin_consensus(rows_data, is_objects=False):
    logger.debug(f"[Report] Running GTIN consensus on {len(rows_data)} rows")
    """
    Applies consensus majority voting across rows sharing the same GTIN
    to heal OCR article and product name mistakes (like prepended letters or missing parts).
    Modifies rows_data in place.

    Args:
        rows_data: list of row dicts or ORM objects.
        is_objects: if True, access fields via getattr/setattr instead of dict operations.
    """
    from collections import defaultdict, Counter
    import re

    # Group items by GTIN
    gtin_groups = defaultdict(list)
    for idx, item in enumerate(rows_data):
        if is_objects:
            gtin = getattr(item, "gtin", None)
            art  = getattr(item, "article", None)
            name = getattr(item, "name", None)
        else:
            gtin = item.get("gtin")
            art  = item.get("article")
            name = item.get("name")

        gtin = str(gtin or "").strip()
        if gtin and len(gtin) >= 10:
            gtin_groups[gtin].append((idx, art, name))

    # Compute consensus article and name for each GTIN
    gtin_consensus_art  = {}
    gtin_consensus_name = {}

    for gtin, items in gtin_groups.items():
        art_candidates  = []
        name_candidates = []

        for _, art, name in items:
            if art:
                cleaned_art = clean_extracted_article(art)
                if len(cleaned_art) >= 3:
                    art_candidates.append(cleaned_art)
            if name:
                name_str = clean_product_name(name, art)
                if len(name_str) >= 2:
                    name_candidates.append(name_str)

        # Article consensus: most frequent, longest among ties
        if art_candidates:
            freqs = Counter(art_candidates)
            max_freq = max(freqs.values())
            top_candidates = [a for a, freq in freqs.items() if freq == max_freq]
            gtin_consensus_art[gtin] = max(top_candidates, key=len)
        else:
            gtin_consensus_art[gtin] = ""

        # Name consensus: case-insensitive voting, preserve dominant case
        if name_candidates:
            name_counts = Counter(n.lower() for n in name_candidates)
            max_name_freq = max(name_counts.values())
            top_lower_names = [n for n, freq in name_counts.items() if freq == max_name_freq]
            best_lower = max(top_lower_names, key=len)

            # Find the original-cased representation of this name
            cased_options = [n for n in name_candidates if n.lower() == best_lower]
            cased_counts = Counter(cased_options)
            gtin_consensus_name[gtin] = cased_counts.most_common(1)[0][0]
        else:
            gtin_consensus_name[gtin] = ""

    # Apply consensus back to the rows
    updated_art_count  = 0
    updated_name_count = 0

    for gtin, items in gtin_groups.items():
        cons_art  = gtin_consensus_art[gtin]
        cons_name = gtin_consensus_name[gtin]

        for idx, original_art, original_name in items:
            item = rows_data[idx]

            if cons_art and original_art != cons_art:
                if is_objects:
                    setattr(item, "article", cons_art)
                else:
                    item["article"] = cons_art
                updated_art_count += 1

            if cons_name and original_name != cons_name:
                if is_objects:
                    setattr(item, "name", cons_name)
                else:
                    item["name"] = cons_name
                updated_name_count += 1

    logger.debug(f"[Report] Consensus completed: updated {updated_art_count} articles, {updated_name_count} names")
    if updated_art_count > 0 or updated_name_count > 0:
        logger.info(
            f"[Consensus] Successfully healed {updated_art_count} article codes "
            f"and {updated_name_count} product names across rows sharing the same GTIN."
        )
