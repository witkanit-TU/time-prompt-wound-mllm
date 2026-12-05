#!/usr/bin/env python3
"""
mask_qc_V1.py
QC of dataset masks against wound masks and against the photo itself. Read-only on data; no API calls.
Writes outputs/qc_V1/mask_qc_V1.csv (all reference images) and contact sheets page_XX.png
(photo | overlay) for images NOT in the heel-review workbook.

Automatic checks
  1. image size == mask size
  2. tissue mask (>0) vs LUTSeg Wound_Masks: IoU as is / rot180 / flip LR / flip UD
     (cannot see an error shared by both masks, e.g. P23T_1)
  3. photo check: how well the mask separates wound from its surroundings in colour,
     for the same 4 orientations (Cohen's d-like contrast of redness + yellowness);
     WoundTissue: IoU of mask with the non-blue part of the cut-out photo.
Flags are prompts for a human look, not verdicts.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from PIL import Image, ImageDraw

import build_reference_V2 as br

BASE = Path(__file__).resolve().parent
OUT = BASE / "outputs" / "qc_V1"
OUT.mkdir(parents=True, exist_ok=True)
cfg = yaml.safe_load((BASE / "config_V4.yaml").read_text(encoding="utf-8"))
ref = pd.read_csv(BASE / cfg["paths"]["reference_csv"])
rev = pd.read_csv(BASE / cfg["paths"]["heel_review_csv"], dtype=str).fillna("")
seen = set(ref.loc[ref["necrosis_pct"] >= 1, "image_uid"])   # the 30 already in the workbook
COL = {"necrosis": (60, 0, 90), "slough": (255, 220, 0)}
TF = {"": lambda m: m, "_rot180": lambda m: m[::-1, ::-1], "_fliplr": lambda m: m[:, ::-1], "_flipud": lambda m: m[::-1]}
MARGIN_IOU, MARGIN_PHOTO = 0.05, 0.25
# by-eye result for flagged images (AI visual check of position only, not a clinical read of the labels)
EYE_ROTATED = {"LUTSeg::P23T_1"}
EYE_OK = {"LUTSeg::" + x for x in ("P10T_6 P11T_2 P13T_2 P13T_3 P14T_1 P23T_4 P25T_1 P28T_3 P28T_4 "
                                   "P29T_2 P6T_1 P6T_2 P6T_5").split()}


def iou(a, b):
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else np.nan


def contrast(m, feat):
    """standardised colour difference, inside the mask vs the rest (0 = no separation)"""
    if m.sum() < 30 or (~m).sum() < 30:
        return np.nan
    a, b = feat[m], feat[~m]
    return float((a.mean() - b.mean()) / np.sqrt((a.var() + b.var()) / 2 + 1e-9))


rows, tiles = [], []
for _, r in ref.iterrows():
    ds = cfg["datasets"][r["dataset"]]
    img = Image.open(r["image_path"]).convert("RGB")
    lab = (br.decode_index_mask(Path(r["mask_path"]), ds["class_map"]) if ds["mask_format"] == "index"
           else br.decode_rgb_mask(Path(r["mask_path"]), ds["colour_map"], ds.get("colour_tolerance", 40)))
    wound = ~np.isin(lab, ["background", "ignore", "unmapped"])
    flags, notes = [], []
    same = img.size == (lab.shape[1], lab.shape[0])
    if not same:
        flags.append("size")
        notes.append(f"image {img.size} mask {lab.shape[::-1]}")
    d = {"image_uid": r["image_uid"]}
    # 2. tissue mask vs wound mask
    ious = {k: np.nan for k in TF}
    if r["dataset"] == "LUTSeg":
        mp = Path(r["mask_path"])
        wp = Path(*["Wound_Masks" if q == "Masks" else q for q in mp.parts])
        assert wp != mp and wp.exists(), wp
        w = np.array(Image.open(wp).convert("L")) > 127
        if w.shape != wound.shape:
            flags.append("wound_mask_size")
        else:
            ious = {k: iou(f(wound), w) for k, f in TF.items()}
            if ious[""] < 0.9:
                flags.append("iou_low")
            if max(ious[k] for k in TF if k) > ious[""] + MARGIN_IOU:
                flags.append("iou_orientation")
    d.update({f"iou{k}": round(v, 4) for k, v in ious.items()})
    # 3. mask vs photo, at reduced size
    s = 300 / max(img.size)
    size = (max(1, round(img.width * s)), max(1, round(img.height * s)))
    small = img.resize(size, Image.LANCZOS)
    sh = lambda m: np.array(Image.fromarray((m * 255).astype(np.uint8)).resize(size, Image.BILINEAR)) >= 128  # noqa: E731
    wm = sh(wound)
    if r["dataset"] == "LUTSeg":
        lc = np.array(small.convert("LAB")).astype(int)
        feat = ((lc[:, :, 1] + 128) % 256 - 128).astype(float)      # a*: green(-) .. red(+)
        ph = {k: contrast(f(wm), feat) for k, f in TF.items()}
    else:
        a = np.array(small).astype(int)
        fg = ~((a[:, :, 2] > 150) & (a[:, :, 0] < 80) & (a[:, :, 1] < 80))
        ph = {k: iou(f(wm), fg) for k, f in TF.items()}
        if ph[""] < 0.9:
            flags.append("photo_iou_low")
    d.update({f"photo{k}": round(v, 3) for k, v in ph.items()})
    if max(ph[k] for k in TF if k) > ph[""] + MARGIN_PHOTO:
        best = max((k for k in TF if k), key=lambda k: ph[k])
        flags.append("photo_orientation")
        notes.append(f"photo fits better with {best[1:]}")
    e = wm[0].sum() + wm[-1].sum() + wm[:, 0].sum() + wm[:, -1].sum()
    d["mask_px_on_border"] = int(e)
    if flags and r["image_uid"] in EYE_ROTATED:
        notes.append("by eye: mask IS rotated 180 deg; tissue % unaffected")
    elif flags and r["image_uid"] in EYE_OK:
        notes.append("by eye: position fits as is (false alarm)")
    d.update(flag=";".join(flags), note="; ".join(notes), in_heel_workbook=int(r["image_uid"] in seen))
    rows.append(d)
    if r["image_uid"] not in seen:
        arr = np.array(small).astype(float)
        for c, rgb in COL.items():
            m = sh(lab == c)
            arr[m] = 0.55 * arr[m] + 0.45 * np.array(rgb)
        p = np.pad(wm, 1)
        edge = wm & ~(p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:])
        arr[edge] = (0, 255, 255)
        tiles.append((r, small, Image.fromarray(arr.astype(np.uint8)), bool(flags)))

pd.DataFrame(rows).to_csv(OUT / "mask_qc_V1.csv", index=False, encoding="utf-8")
W, H, NC, NR = 620, 330, 3, 4
for k in range(0, len(tiles), NC * NR):
    pg = Image.new("RGB", (NC * W, NR * H), "white")
    dr = ImageDraw.Draw(pg)
    for j, (r, o, v, fl) in enumerate(tiles[k:k + NC * NR]):
        x, y = (j % NC) * W + 5, (j // NC) * H
        dr.text((x, y + 6), f"{r['image_uid']}  nec {r['necrosis_pct']:.1f}%  slough {r['slough_pct']:.1f}%" +
                ("  [FLAG]" if fl else ""), fill="red" if fl else "black", font_size=16)
        pg.paste(o, (x, y + 28))
        pg.paste(v, (x + 305, y + 28))
    pg.save(OUT / f"page_{k // (NC * NR) + 1:02d}.png")
print(f"{len(rows)} images checked; contact sheets: {len(tiles)} images, {-(-len(tiles) // (NC * NR))} pages")
