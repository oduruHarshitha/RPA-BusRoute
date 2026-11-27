"""Write the results to a formatted Excel workbook."""
from __future__ import annotations

from pathlib import Path
from typing import Dict

import pandas as pd
from openpyxl import load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

HEADER_FILL = PatternFill("solid", start_color="1F4E78")
HEADER_FONT = Font(bold=True, color="FFFFFF")


def write_excel(path: str | Path, sheets: Dict[str, pd.DataFrame]) -> None:
    """Write each DataFrame to its own sheet with a styled header, filters and frozen top row."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        for name, df in sheets.items():
            df.to_excel(writer, sheet_name=name[:31], index=False)

    wb = load_workbook(path)
    for ws in wb.worksheets:
        ws.freeze_panes = "A2"
        if ws.max_row > 1 and ws.max_column > 0:
            ws.auto_filter.ref = ws.dimensions
        for cell in ws[1]:
            cell.fill, cell.font = HEADER_FILL, HEADER_FONT
            cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        # column width from the first 200 rows (cheap even for 30,000-row sheets)
        for idx in range(1, ws.max_column + 1):
            letter = get_column_letter(idx)
            lengths = [len(str(c.value)) for c in ws[letter][:200] if c.value is not None]
            ws.column_dimensions[letter].width = min(max(lengths or [10]) + 3, 60)
    wb.save(path)
