"""Post-hoc sensitivity analysis on the LUTSeg 46-image gold-standard subset (9 patients).

Why: LUTSeg PDF shows only the gold subset was annotated by all 5 clinicians; the other 95
images have a single annotator. This re-estimates the primary paired accuracy difference
(TIME - zero-shot) on the gold subset with two references:
  R1 = released mask (the clinician mask chosen by vote = reference used in the main analysis)
  R2 = majority of 5 clinicians (>=3/5 masks meet the same 1% rule)
Same rules as the main analysis: tissue % of wound area (labels not 0/255), present >= 1%;
run 1, R/H/P = incorrect; patient-cluster percentile bootstrap (config reps/seed).
No new API calls. Labelled post hoc (decided 2026-12-05 after main results).

Run from the device study folder:
  python analyze_gold_V1.py --config config_V8.yaml
Outputs: outputs/results_V2/gold/gold_sensitivity_V1.xlsx (+ console summary)
"""
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd, yaml
from PIL import Image
import analyze_pilot_V4 as A   # reuse the locked statistics functions

NONVIABLE = (2, 4)          # Slough, Necrotic tissue (LUTSeg class_map.json)
NOT_WOUND = (0, 255)        # background, ignore
USERS = ["user_4", "user_5", "user_6", "user_7", "user_9"]


def pct(mask_path: Path) -> dict:
    a = np.array(Image.open(mask_path))
    wound = ~np.isin(a, NOT_WOUND)
    n = int(wound.sum())
    nec = float((a == 4).sum()) / n * 100 if n else np.nan
    slo = float((a == 2).sum()) / n * 100 if n else np.nan
    return {"necrosis_pct": nec, "slough_pct": slo, "nonviable_pct": nec + slo}


def fleiss_binary(x: np.ndarray) -> float:
    """x: images x raters, 0/1."""
    n = x.shape[1]
    cnt = np.stack([(x == 0).sum(1), (x == 1).sum(1)], 1)
    return A.fleiss_kappa(cnt)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", default="config_V8.yaml")
    args = ap.parse_args()
    base = Path(args.config).resolve().parent
    cfg = yaml.safe_load((base / args.config).read_text(encoding="utf-8"))
    Acfg = cfg["analysis"]; reps, seed, alpha = Acfg["bootstrap_reps"], cfg["seed"], Acfg["alpha"]
    thr = cfg["reference_rules"]["presence_threshold_pct"]
    G = base / "data" / "LUTSeg" / "gold_standard"
    out = base / cfg["paths"]["results_dir"] / "gold"; out.mkdir(parents=True, exist_ok=True)

    # ---- per-clinician reference on the gold subset
    rows = []
    for line in open(G / "manifest.jsonl", encoding="utf-8"):
        d = json.loads(line)
        stem = Path(d["image_key"]).stem
        r = {"image_uid": f"LUTSeg::{stem}", "image_key": d["image_key"]}
        for u in USERS:
            p = pct(G / d[f"{u}_tissue_mask"].split("gold_standard/")[1])
            r[f"{u}_nonviable_pct"] = p["nonviable_pct"]
            r[f"{u}_nv"] = int(p["nonviable_pct"] >= thr)
        r["n_raters_nonviable"] = sum(r[f"{u}_nv"] for u in USERS)
        r["ref_majority5"] = int(r["n_raters_nonviable"] >= 3)
        rows.append(r)
    gold = pd.DataFrame(rows)

    ref = pd.read_csv(base / cfg["paths"]["reference_csv"])
    gold = gold.merge(ref[["image_uid", "patient_id", "nonviable_present", "debridement_indicated"]],
                      on="image_uid", how="left", validate="1:1")
    assert gold["nonviable_present"].notna().all(), "gold image missing from reference_V2.csv"
    gold = gold.rename(columns={"nonviable_present": "ref_released"})
    kappa5 = fleiss_binary(gold[[f"{u}_nv" for u in USERS]].values)
    agree_rel_maj = float((gold.ref_released == gold.ref_majority5).mean())

    pr = pd.read_csv(base / cfg["paths"]["parsed_csv"])
    pr = pr[pr["image_uid"].isin(gold.image_uid)]
    zero, timep = cfg["prompts"][0], cfg["prompts"][1]
    k_mod = len(cfg["models"])

    res, acc = [], []
    variants = [("R1_released_mask", "ref_released", "pred_nonviable_present"),
                ("R2_majority_of_5", "ref_majority5", "pred_nonviable_present"),
                # debridement_indicated == nonviable >= 1% here (heel exception applied to 0 images)
                ("R1_released_mask_debridement", "ref_released", "pred_debridement_indicated"),
                ("R2_majority_of_5_debridement", "ref_majority5", "pred_debridement_indicated")]
    for label, rcol, pcol in variants:
        ip = A.image_level_predictions(pr, pcol, "run1", cfg["primary_run"])
        d = ip.merge(gold[["image_uid", "patient_id", rcol]], on="image_uid")
        d["c"] = A.correctness(d["pred"], d[rcol], "incorrect")
        for (m, p), s in d.groupby(["model_name", "prompt"]):
            k, n = int(s.c.sum()), len(s)
            lo, hi = A.wilson(k, n, alpha)
            acc.append({"analysis": label, "model": m, "prompt": p, "n": n, "prevalence": s[rcol].mean(),
                        "accuracy": k / n, "acc_lo": lo, "acc_hi": hi})
        for m, s in d.groupby("model_name"):
            z = s[s.prompt == zero].set_index("image_uid"); t = s[s.prompt == timep].set_index("image_uid")
            ids = z.index.intersection(t.index)
            pair = pd.DataFrame({"cz": z.loc[ids, "c"], "ct": t.loc[ids, "c"], "pid": z.loc[ids, "patient_id"]})
            b = int(((pair.ct == 1) & (pair.cz == 0)).sum()); c = int(((pair.ct == 0) & (pair.cz == 1)).sum())
            grp = np.array([g[["ct", "cz"]].values for _, g in pair.groupby("pid")], dtype=object)
            (lo, hi, slo, shi), bse = A.cluster_boot_q(
                grp, lambda gs: (sum(x[:, 0].sum() for x in gs) - sum(x[:, 1].sum() for x in gs)) /
                sum(len(x) for x in gs), reps, seed,
                [100 * alpha / 2, 100 * (1 - alpha / 2), 100 * alpha / k_mod / 2, 100 * (1 - alpha / k_mod / 2)])
            res.append({"analysis": label, "model": m, "n_images": len(pair), "n_patients": pair.pid.nunique(),
                        "acc_zero_shot": pair.cz.mean(), "acc_time": pair.ct.mean(),
                        "diff_time_minus_zero": (b - c) / len(pair), "ci95_lo": lo, "ci95_hi": hi,
                        "ci98.33_lo": slo, "ci98.33_hi": shi, "b_time_only": b, "c_zero_only": c,
                        "p_midp_mcnemar": A.midp_mcnemar(b, c)})
    res = pd.DataFrame(res); acc = pd.DataFrame(acc)
    info = pd.DataFrame({"item": ["gold images", "gold patients", "prevalence released", "prevalence majority-of-5",
                                  "agreement released vs majority-of-5", "Fleiss kappa 5 raters (nonviable >=1%)",
                                  "bootstrap", "note"],
                         "value": [len(gold), gold.patient_id.nunique(), gold.ref_released.mean(),
                                   gold.ref_majority5.mean(), agree_rel_maj, kappa5, f"{reps} reps, seed {seed}",
                                   "POST HOC sensitivity analysis; no new API calls; run 1, R/H/P = incorrect"]})
    with pd.ExcelWriter(out / "gold_sensitivity_V1.xlsx") as w:
        info.to_excel(w, "info", index=False); res.to_excel(w, "paired_difference", index=False)
        acc.to_excel(w, "accuracy", index=False); gold.to_excel(w, "gold_reference", index=False)
    pd.set_option("display.width", 200)
    print(info.to_string(index=False)); print()
    print(res[["analysis", "model", "n_images", "acc_zero_shot", "acc_time", "diff_time_minus_zero",
               "ci95_lo", "ci95_hi", "b_time_only", "c_zero_only"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
