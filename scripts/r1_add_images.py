#!/usr/bin/env python3
"""Add an Images sheet to the existing R1 workbooks. Cases are not reselected."""
import io
from pathlib import Path
from openpyxl import load_workbook
from openpyxl.drawing.image import Image as XLImage
from openpyxl.styles import Alignment, Font
from PIL import Image

pack = Path("R1_pack")
for k in (1, 2):
    wb = load_workbook(pack / f"R1_reviewer{k}.xlsx")
    ws = wb.create_sheet("Images", index=2)  # right after Stage A
    ws.append(["Case ID", "File", "Image"])
    ws.column_dimensions["A"].width = 18
    ws.column_dimensions["B"].width = 10
    ws.column_dimensions["C"].width = 110
    row, count = 2, 0
    for case in wb["Stage A"].iter_rows(min_row=2, max_col=1, values_only=True):
        for f in sorted((pack / "images" / case[0]).iterdir()):
            im = Image.open(f).convert("RGB")
            im.thumbnail((750, 500))  # shrinks large images, never enlarges
            buf = io.BytesIO()
            im.save(buf, "PNG")
            ws.cell(row, 1, case[0])
            ws.cell(row, 2, f.name)
            ws.add_image(XLImage(buf), f"C{row}")
            ws.row_dimensions[row].height = im.height * 0.75 + 6
            row, count = row + 1, count + 1
    for cells in ws.iter_rows():
        for c in cells:
            c.font = Font(name="Arial", bold=c.row == 1)
            c.alignment = Alignment(vertical="top")
    ws.freeze_panes = "A2"
    out = pack / f"R1_reviewer{k}_with_images.xlsx"
    wb.save(out)
    print(out, count, "images")