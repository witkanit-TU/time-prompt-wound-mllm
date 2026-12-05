#!/usr/bin/env python3
"""
make_heel_review_xlsx_V1.py
Build inputs/heel_eschar_review_20261203_V1.xlsx for the PI: one row per image whose
stable_dry_eschar is blank in inputs/heel_eschar_review_V2.csv. No API calls.
Will not overwrite an existing xlsx (it may hold the PI's answers).

    python make_heel_review_xlsx_V1.py [--thumbs FOLDER]
"""
import argparse
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from openpyxl import Workbook
from openpyxl.drawing.image import Image as XLImage
from openpyxl.drawing.spreadsheet_drawing import AnchorMarker, OneCellAnchor
from openpyxl.drawing.xdr import XDRPositiveSize2D
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.utils.units import pixels_to_EMU
from openpyxl.worksheet.datavalidation import DataValidation
from PIL import Image

import build_reference_V2 as br

BASE = Path(__file__).resolve().parent
OUT = BASE / "inputs" / "heel_eschar_review_20261203_V1.xlsx"
SIDE = 300                       # px, longest side of a thumbnail
ALPHA = 0.45
COLOUR = {"necrosis": (60, 0, 90), "slough": (255, 220, 0)}
OUTLINE = (0, 255, 255)
# Published mask is rotated 180 deg relative to the photo (checked by eye, 2026-12-03).
# Rotated back for DISPLAY only; dataset files are not changed, and tissue % do not depend on rotation.
ROT180 = {"LUTSeg::P23T_1"}
ap = argparse.ArgumentParser()
ap.add_argument("--thumbs", help="also save thumbnails here (for checking)")
a = ap.parse_args()
if OUT.exists():
    sys.exit(f"{OUT.name} already exists; not overwritten.")

cfg = yaml.safe_load((BASE / "config_V4.yaml").read_text(encoding="utf-8"))
rev = pd.read_csv(BASE / cfg["paths"]["heel_review_csv"], dtype=str).fillna("")
ref = pd.read_csv(BASE / cfg["paths"]["reference_csv"])
pilot = set(pd.read_csv(BASE / cfg["paths"]["pilot_list_csv"])["image_uid"])
todo = ref[ref["image_uid"].isin(rev.loc[rev["stable_dry_eschar"] == "", "image_uid"])]
todo = todo.sort_values("necrosis_pct", ascending=False).reset_index(drop=True)


def thumbs(row):
    """(original, overlay): tissue colours at 45% over the photo + wound outline."""
    ds = cfg["datasets"][row["dataset"]]
    img = Image.open(row["image_path"]).convert("RGB")
    lab = (br.decode_index_mask(Path(row["mask_path"]), ds["class_map"]) if ds["mask_format"] == "index"
           else br.decode_rgb_mask(Path(row["mask_path"]), ds["colour_map"], ds.get("colour_tolerance", 40)))
    if row["image_uid"] in ROT180:
        lab = lab[::-1, ::-1]
    scale = SIDE / max(img.size)
    size = (round(img.width * scale), round(img.height * scale))
    small = img.resize(size, Image.LANCZOS)

    def shrink(m):
        return np.array(Image.fromarray((m * 255).astype(np.uint8)).resize(size, Image.BILINEAR)) >= 128

    arr = np.array(small).astype(float)
    for cls, col in COLOUR.items():
        m = shrink(lab == cls)
        arr[m] = (1 - ALPHA) * arr[m] + ALPHA * np.array(col)
    w = shrink(~np.isin(lab, ["background", "ignore", "unmapped"]))
    p = np.pad(w, 1)
    inner = p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:]
    arr[w & ~inner] = OUTLINE
    return small, Image.fromarray(arr.astype(np.uint8))


wb = Workbook()
ws = wb.active
ws.title = "review"
COLS = [("no", 5), ("image_uid", 25), ("dataset", 14), ("patient_id", 24), ("in_pilot", 9),
        ("necrosis_pct", 13), ("slough_pct", 12), ("ภาพต้นฉบับ", 45), ("mask overlay", 45),
        ("heel", 14), ("stable_dry_eschar", 20), ("reviewer", 18), ("note", 42)]
F = "Arial"
thin = Side(style="thin", color="BFBFBF")
box = Border(left=thin, right=thin, top=thin, bottom=thin)
yellow = PatternFill("solid", fgColor="FFF9D6")
for c, (name, width) in enumerate(COLS, 1):
    x = ws.cell(1, c, name)
    x.font = Font(name=F, size=11, bold=True, color="FFFFFF")
    x.fill = PatternFill("solid", fgColor="1F3864")
    x.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    x.border = box
    ws.column_dimensions[get_column_letter(c)].width = width
ws.row_dimensions[1].height = 30
ws.freeze_panes = "C2"


def place(im, row, col):
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    buf.seek(0)
    xi = XLImage(buf)
    xi.width, xi.height = im.size
    mark = AnchorMarker(col=col - 1, colOff=pixels_to_EMU(8), row=row - 1, rowOff=pixels_to_EMU(8))
    xi.anchor = OneCellAnchor(_from=mark, ext=XDRPositiveSize2D(pixels_to_EMU(im.width), pixels_to_EMU(im.height)))
    ws.add_image(xi)


for i, r in todo.iterrows():
    n = i + 2
    vals = [i + 1, r["image_uid"], r["dataset"],
            r["patient_id"] if r["patient_id_known"] else "ไม่ทราบ (unknown)",
            "☑" if r["image_uid"] in pilot else "☐",
            round(r["necrosis_pct"], 1), round(r["slough_pct"], 1), None, None, None, None, None,
            ("ตรวจ mask ด้วย: necrosis ใน mask สูงมาก ตรงกับภาพหรือไม่" if r["dataset"] == "WoundTissue" else
             "mask ต้นฉบับกลับหัว 180° ภาพ overlay นี้หมุนให้ตรงแล้ว (ค่า % ไม่เปลี่ยน)" if r["image_uid"] in ROT180 else None)]
    for c, v in enumerate(vals, 1):
        x = ws.cell(n, c, v)
        x.font = Font(name=F, size=11)
        x.border = box
        x.alignment = Alignment(horizontal="left" if c in (2, 4, 13) else "center", vertical="center", wrap_text=True)
        if c in (6, 7):
            x.number_format = "0.0"
        if c >= 10:
            x.fill = yellow
    ws.row_dimensions[n].height = (SIDE + 16) * 0.75
    o, v = thumbs(r)
    place(o, n, 8)
    place(v, n, 9)
    if a.thumbs:
        s = Image.new("RGB", (2 * SIDE, SIDE), "white")
        s.paste(o, (0, 0)); s.paste(v, (SIDE, 0))
        s.save(Path(a.thumbs) / f"{i + 1:02d}.png")

last = len(todo) + 1
for col, opts, title in [("J", "yes,no,unknown", "heel"), ("K", "yes,no,not_assessable", "stable_dry_eschar")]:
    dv = DataValidation(type="list", formula1=f'"{opts}"', allow_blank=True, showErrorMessage=True,
                        showInputMessage=True, errorStyle="stop", errorTitle=title,
                        error="เลือกจากรายการ: " + opts, promptTitle=title, prompt=opts.replace(",", " / "))
    dv.add(f"{col}2:{col}{last}")
    ws.add_data_validation(dv)
ws.page_setup.orientation = "landscape"
ws.page_setup.fitToWidth, ws.page_setup.fitToHeight = 1, 0
ws.sheet_properties.pageSetUpPr.fitToPage = True
ws.print_title_rows = "1:1"

hs = wb.create_sheet("คำอธิบาย")
hs.column_dimensions["A"].width = 30
hs.column_dimensions["B"].width = 110
T = [
    ("วิธีกรอก", None),
    ("ช่องที่ต้องกรอก", "พื้นเหลืองอ่อนในชีต review: heel, stable_dry_eschar, reviewer (ต้องครบทั้ง 30 แถว) ส่วน note ไม่บังคับ"),
    ("ช่องอื่น", "ห้ามแก้ image_uid และห้ามลบแถว โปรแกรมนำเข้าใช้ image_uid จับคู่ข้อมูล"),
    ("ตัวอย่าง (ไม่ใช่ข้อมูลจริง)", "heel = no | stable_dry_eschar = not_assessable | reviewer = PI-1 | note = แผลไม่อยู่ที่ส้นเท้า"),
    ("heel", "yes = เห็นว่าแผลอยู่ที่ส้นเท้า | no = ไม่ใช่ส้นเท้า | unknown = ตัดสินจากภาพไม่ได้"),
    ("stable_dry_eschar", "yes = เข้านิยามด้านล่างครบเท่าที่เห็น | no = ไม่เข้านิยาม | not_assessable = ตัดสินจากภาพไม่ได้"),
    ("นิยามและผลต่อ reference", None),
    ("stable dry heel eschar", "ตามแนวทาง NPIAP/EPUAP/PPPIA 2019: eschar ที่ส้นเท้าซึ่งแห้ง แข็ง ยึดติดแน่น ไม่มี erythema ไม่มี fluctuance ไม่มี drainage และไม่มีอาการติดเชื้อ "
     "[[ตรวจ: PI เทียบถ้อยคำกับต้นฉบับแนวทางก่อนอ้างอิง]]"),
    ("ข้อจำกัดของภาพ", "fluctuance ความแข็ง และอาการติดเชื้อบางอย่างต้องตรวจร่างกาย ภาพเดียวยืนยันไม่ได้ ถ้าไม่มั่นใจให้เลือก not_assessable"),
    ("ผลต่อ reference", "ถ้า heel = yes และ stable_dry_eschar = yes → debridement_indicated = 0 และ debridement_type = none กรณีอื่นใช้ค่าจาก mask ตามเดิม"),
    ("ข้อมูลภาพ", None),
    ("LUTSeg", "README ของชุดข้อมูลระบุว่าเป็นแผลเรื้อรังที่เกี่ยวกับโรคเรื้อน (leprosy) metadata ไม่มีตำแหน่งแผล ให้ตัดสินจากภาพ "
     "ถ้าตัดสินไม่ได้ให้เลือก unknown / not_assessable"),
    ("WoundTissue img (12), img (20)", "necrosis จาก mask สูงมาก (100% และ 95.7%) ให้ตรวจว่า mask ตรงกับภาพหรือไม่ และเขียนผลใน note"),
    ("mask overlay", "ม่วงเข้ม = necrosis | เหลือง = slough (โปร่ง 45%) | เส้นสีฟ้า = ขอบแผล | บริเวณในขอบที่ไม่มีสี = เนื้อเยื่อชนิดอื่น"),
    ("LUTSeg P23T_1", "mask ในชุดข้อมูลหมุนกลับหัว 180° เทียบกับภาพ overlay ในไฟล์นี้หมุนให้ตรงเพื่อแสดงผลเท่านั้น ค่าร้อยละไม่เปลี่ยน"),
    ("necrosis_pct, slough_pct", "ร้อยละของพื้นที่แผลจาก mask (reference_V2.csv) เรียง necrosis จากมากไปน้อย"),
    ("in_pilot", "☑ = อยู่ในรายชื่อ pilot 30 ภาพ | ☐ = ไม่อยู่"),
    ("ภาพย่อ", "ด้านยาว 300 px ถ้าต้องดูรายละเอียด ให้เปิดไฟล์ต้นฉบับใน data/LUTSeg/Images หรือ data/WoundTissue/image"),
]
for n, (k, v) in enumerate(T, 1):
    A, B = hs.cell(n, 1, k), hs.cell(n, 2, v)
    A.font = Font(name=F, size=13 if v is None else 11, bold=True, color="1F3864" if v is None else "000000")
    B.font = Font(name=F, size=11)
    A.alignment = B.alignment = Alignment(vertical="top", wrap_text=True)
    hs.row_dimensions[n].height = 26 if v is None else (34 if len(v) > 105 else 20)
wb.save(OUT)
print(f"{len(todo)} rows, {len(ws._images)} images -> {OUT} ({OUT.stat().st_size / 1e6:.1f} MB)")
