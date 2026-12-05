#!/usr/bin/env python3
"""
build_reference_V2.py
Convert tissue segmentation masks from public wound datasets into an image-level
reference standard (tissue %, binary presence flags, debridement labels).

Usage:
    python build_reference_V2.py --config config_V2.yaml

Output: CSV at paths.reference_csv with one row per image.
Requires: numpy, pandas, pillow, pyyaml
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from PIL import Image

CANONICAL = ["granulation", "slough", "necrosis", "epithelial", "other"]
IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


# --------------------------------------------------------------------------- io
def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def index_files(folder: Path) -> dict[str, Path]:
    """Map file stem -> path, searching recursively (handles Test/TrainVal sub-folders)."""
    out: dict[str, Path] = {}
    for p in folder.rglob("*"):
        if p.suffix.lower() in IMG_EXT and p.is_file():
            out.setdefault(p.stem, p)
    return out


def load_patient_ids(root: Path, metadata_name: str | None,
                     loc_keys: list[str] | None = None, locs: dict | None = None) -> dict[str, str]:
    """Read patient pseudonyms (and wound location, into `locs`) from metadata.jsonl if present."""
    if not metadata_name:
        return {}
    meta = root / metadata_name
    if not meta.exists():
        return {}
    ids: dict[str, str] = {}
    loc_keys = [k.lower() for k in (loc_keys or [])]
    with open(meta, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            pid = next((str(v) for k, v in rec.items() if "patient" in k.lower()), None)
            img = next((str(v) for k, v in rec.items()
                        if k.lower() in {"image", "image_path", "file_name", "filename", "image_file"}), None)
            if pid and img:
                ids[Path(img).stem] = pid
            if img and locs is not None:
                loc = next((str(v) for k, v in rec.items()
                            if any(w in k.lower() for w in loc_keys) and v), None)
                if loc:
                    locs[Path(img).stem] = loc
    return ids


# ------------------------------------------------------------------ mask decode
def decode_index_mask(path: Path, class_map: dict) -> np.ndarray:
    """Return array of canonical class names from a single-channel ID mask."""
    arr = np.array(Image.open(path))
    if arr.ndim == 3:  # paletted saved as RGB by mistake -> refuse loudly
        raise ValueError(f"{path} is multi-channel; expected single-channel ID mask")
    lut = {int(k): v for k, v in class_map.items()}
    out = np.full(arr.shape, "unmapped", dtype=object)
    for k, v in lut.items():
        out[arr == k] = v
    return out


def decode_rgb_mask(path: Path, colour_map: dict, tol: float) -> np.ndarray:
    """Nearest-colour decoding for RGB-coded masks (anti-aliased edges -> nearest class)."""
    arr = np.array(Image.open(path).convert("RGB")).astype(np.int32)
    cols = np.array([[int(c) for c in k.split(",")] for k in colour_map], dtype=np.int32)
    names = np.array(list(colour_map.values()), dtype=object)
    d = np.sqrt(((arr[:, :, None, :] - cols[None, None, :, :]) ** 2).sum(-1))
    nearest = d.argmin(-1)
    out = names[nearest]
    out[d.min(-1) > tol] = "unmapped"
    return out


# ------------------------------------------------------------- per-image labels
def summarise(labels: np.ndarray) -> dict:
    flat = labels.ravel()
    wound = ~np.isin(flat, ["background", "ignore", "unmapped"])
    n_wound = int(wound.sum())
    res = {"wound_pixels": n_wound, "unmapped_pixels": int((flat == "unmapped").sum())}
    for c in CANONICAL:
        n = int((flat == c).sum())
        res[f"{c}_pct"] = 100.0 * n / n_wound if n_wound else np.nan
    res["nonviable_pct"] = res["slough_pct"] + res["necrosis_pct"] if n_wound else np.nan
    return res


def add_flags(row: dict, rules: dict, has_labels: list[str]) -> dict:
    thr = rules["presence_threshold_pct"]
    has_nec, has_slo = "necrosis" in has_labels, "slough" in has_labels

    def flag(pct, ok, t):
        return (int(pct >= t) if not np.isnan(pct) else np.nan) if ok else np.nan

    row["necrosis_present"] = flag(row["necrosis_pct"], has_nec, thr)
    row["slough_present"] = flag(row["slough_pct"], has_slo, thr)
    both = has_nec and has_slo
    row["nonviable_present"] = flag(row["nonviable_pct"], both, thr)
    for t in rules.get("sensitivity_thresholds_pct", []):
        tag = "gt0" if t < 0.01 else f"ge{t:g}"
        row[f"nonviable_present_{tag}"] = flag(row["nonviable_pct"], both, t)

    d = rules["debridement"]
    if both and not np.isnan(row["nonviable_pct"]):
        ind = row["nonviable_pct"] >= d["indicated_if_nonviable_pct_ge"]
        surg = (row["necrosis_pct"] >= d["surgical_if_necrosis_pct_ge"]) or \
               (row["nonviable_pct"] >= d["surgical_if_nonviable_pct_ge"])
        row["debridement_indicated"] = int(ind)
        row["debridement_type"] = ("sharp_or_surgical" if (ind and surg)
                                   else "autolytic_or_enzymatic" if ind else "none")
    else:
        row["debridement_indicated"] = np.nan
        row["debridement_type"] = None
    return row


# ------------------------------------------------------------------------ main
def build(cfg: dict, base: Path) -> pd.DataFrame:
    rows = []
    for ds_name, ds in cfg["datasets"].items():
        if ds.get("role") in (None, False, "off"):  # YAML parses bare off as False
            print(f"[skip] {ds_name} (role=off)")
            continue
        root = (base / ds["root"]).resolve()
        img_dir, msk_dir = root / ds["images_dir"], root / ds["masks_dir"]
        other = ds.get("skip_if_present")
        if other and (base / cfg["datasets"][other]["root"] / cfg["datasets"][other]["images_dir"]).exists():
            print(f"[skip] {ds_name} ({other} found; avoids duplicate images)")
            continue
        if not img_dir.exists() or not msk_dir.exists():
            print(f"[warn] {ds_name}: missing {img_dir} or {msk_dir} - download first", file=sys.stderr)
            continue
        imgs, msks = index_files(img_dir), index_files(msk_dir)
        locs: dict[str, str] = {}
        pids = load_patient_ids(root, ds.get("metadata_jsonl"),
                                cfg["reference_rules"].get("location_metadata_keys"), locs)
        common = sorted(set(imgs) & set(msks))
        print(f"[{ds_name}] images={len(imgs)} masks={len(msks)} paired={len(common)} "
              f"patient_ids={'yes' if pids else 'no'} location={'yes' if locs else 'no'}")
        for stem in common:
            # patient ID: metadata.jsonl > "Patient_xx" parent folder > image itself
            if stem not in pids and imgs[stem].parent.name.lower().startswith("patient"):
                pids[stem] = imgs[stem].parent.name
            if ds["mask_format"] == "index":
                lab = decode_index_mask(msks[stem], ds["class_map"])
            else:
                lab = decode_rgb_mask(msks[stem], ds["colour_map"], ds.get("colour_tolerance", 40))
            w, h = Image.open(imgs[stem]).size
            row = {
                "image_uid": f"{ds_name}::{stem}",
                "dataset": ds_name,
                "role": ds["role"],
                # no patient ID available -> each image treated as its own cluster
                "patient_id": f"{ds_name}::{pids.get(stem, stem)}",
                "patient_id_known": int(stem in pids),
                "image_path": str(imgs[stem]),
                "mask_path": str(msks[stem]),
                "width": w, "height": h,
                "wound_location": locs.get(stem),
            }
            row.update(summarise(lab))
            row = add_flags(row, cfg["reference_rules"], ds.get("has_labels", []))
            rows.append(row)
    return pd.DataFrame(rows)


HEEL_WORDS = ("heel", "calcane")


def apply_heel_exception(df: pd.DataFrame, cfg: dict, base: Path) -> pd.DataFrame:
    """NPIAP/EPUAP/PPPIA 2019: stable, hard, dry heel eschar -> do not debride.
    Location comes from metadata when available; stable/dry status needs PI review
    (a mask cannot show it). A review template is written on first run."""
    thr = cfg["reference_rules"]["presence_threshold_pct"]
    path = base / cfg["paths"]["heel_review_csv"]
    auto_heel = df["wound_location"].fillna("").astype(str).str.lower().apply(
        lambda x: "yes" if any(w in x for w in HEEL_WORDS) else ("no" if x else "unknown"))
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tpl = pd.DataFrame({"image_uid": df["image_uid"], "heel": auto_heel,
                            "stable_dry_eschar": "", "reviewer": "", "note": ""})
        # only images with necrosis need a stable/dry eschar decision
        tpl.loc[df["necrosis_pct"].fillna(0) < thr, "stable_dry_eschar"] = "no"
        tpl.to_csv(path, index=False)
        print(f"[heel] review template written -> {path} (PI to fill heel / stable_dry_eschar)")
    rev = pd.read_csv(path, dtype=str).fillna("")
    df = df.merge(rev[["image_uid", "heel", "stable_dry_eschar"]], on="image_uid", how="left")
    df["heel"] = df["heel"].replace("", np.nan).fillna(auto_heel).str.lower()
    df["stable_dry_eschar"] = (df["stable_dry_eschar"].replace("", np.nan)
                               .fillna("not_reviewed").str.lower())
    df["heel_stable_eschar_exception"] = ((df["heel"] == "yes") &
                                          (df["stable_dry_eschar"] == "yes")).astype(int)
    if cfg["reference_rules"]["debridement"].get("heel_stable_eschar_exception", False):
        m = df["heel_stable_eschar_exception"] == 1
        df.loc[m, "debridement_indicated"] = 0
        df.loc[m, "debridement_type"] = "none"
    n_pend = int(((df["necrosis_pct"].fillna(0) >= thr) &
                  (df["stable_dry_eschar"] == "not_reviewed")).sum())
    print(f"[heel] heel=yes: {int((df['heel'] == 'yes').sum())} | exception applied: "
          f"{int(df['heel_stable_eschar_exception'].sum())} | necrosis images awaiting PI review: {n_pend}")
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config_V2.yaml")
    args = ap.parse_args()
    cfg_path = Path(args.config).resolve()
    cfg = load_config(str(cfg_path))
    base = cfg_path.parent
    df = build(cfg, base)
    if df.empty:
        sys.exit("No images found. Check dataset paths in config.")
    df = apply_heel_exception(df, cfg, base)
    out = base / cfg["paths"]["reference_csv"]
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)

    # quick audit printed to console
    print(f"\nSaved {len(df)} rows -> {out}")
    cols = ["necrosis_present", "slough_present", "nonviable_present", "debridement_indicated"]
    print(df.groupby("dataset")[cols].agg(["count", "sum"]).to_string())
    bad = df[df["unmapped_pixels"] > 0.01 * (df["width"] * df["height"])]
    if len(bad):
        print(f"\n[check] {len(bad)} masks have >1% unmapped pixels (colour map?):")
        print(bad[["image_uid", "unmapped_pixels"]].head(10).to_string(index=False))


if __name__ == "__main__":
    main()
