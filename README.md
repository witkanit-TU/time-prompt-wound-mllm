
data/
__pycache__/
*.pyc
.env
*.key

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

#!/usr/bin/env python3
"""
analyze_pilot_V4.py
= analyze_pilot_V3.py + primary framing = ESTIMATION (config V8, PI decision 2026-12-04 after pilot):
  - first sheet "primary_estimation": per model, paired accuracy difference TIME - zero-shot for the
    primary outcome (run 1, R/H/P = incorrect), 95% CI by patient-cluster bootstrap (bootstrap_reps,
    seed) and a supplementary simultaneous CI at 1 - alpha/k (k = number of models; 98.33% for 3),
    from the same bootstrap draws; n images, n patients. No hypothesis test is primary.
  - McNemar mid-p + Holm keep their numbers but move to sheet "mcnemar_secondary" (column role).
  - sheet "precision": expected 95% / simultaneous CI half-width at n = all primary images, from the
    pilot discordance (iid formula, and inflated by the design effect observed in the bootstrap);
    Connor sample size kept for information in "sample_size_connor_info".
analyze_pilot_V3.py = analyze_pilot_V2.py, except:
  - primary analysis, sensitivity, secondary outcomes, heel subgroup and sample size use ONLY
    images with role == primary (V2 pooled every parsed image)
  - role == secondary images are reported separately as subgroup/analysis_set
    "exploratory_secondary": no Holm adjustment, never pooled with primary
  - status, Fleiss and debridement-type tables have an analysis_set column
  - DISABLED (ENABLE_EXPERT = False; PI 2026-12-04: expert debridement not used in this study, kept
    for future work in ..\\future_expert_debridement). When enabled and
    inputs/expert_debridement_review_V1.csv exists (import_expert_review_V1.py): sheet
    exploratory_expert = single-expert, photo-only, blinded debridement judgement compared with the
    mask reference (Cohen kappa, quadratic-weighted kappa for type) and with each model x prompt
    (run 1, valid answers; Se/Sp/accuracy/kappa). Exploratory only: no Holm, primary untouched.
Statistics functions are unchanged.
Paired comparison of TIME-structured vs zero-shot prompting.

Pre-specified (MF09_1 V2):
  Primary   : run 1, R/H/P responses counted as wrong, mid-p McNemar per model,
              Holm across the 3 models (primary outcome only)
  Sensitivity: exact conditional McNemar; R/H/P excluded; majority-of-3 instead of run 1;
              presence threshold >0% and >=5%; per dataset; heel subgroup
  Secondary : Se / Sp / PPV / NPV (Wilson 95% CI), necrosis & slough separately,
              debridement indication and type, Fleiss kappa (patient-cluster bootstrap CI),
              % images identical across runs, V/R/H/P rates
  Paired accuracy difference: 95% CI by patient-cluster bootstrap (2,000 reps)

Outputs (paths.results_dir): one CSV per table + results_V4.xlsx
Usage:  python analyze_pilot_V4.py --config config_V8.yaml [--subset pilot|main|all]
Requires: numpy, pandas, pyyaml (openpyxl optional)
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd
import yaml

Z = NormalDist()
# PI decision 2026-12-04: the single-expert debridement review is NOT used in this study.
ENABLE_EXPERT = False


# ------------------------------------------------------------------ statistics
def wilson(k: int, n: int, a: float = 0.05) -> tuple[float, float]:
    if n == 0:
        return (np.nan, np.nan)
    z = Z.inv_cdf(1 - a / 2)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - h), min(1.0, c + h))


def _binom_cdf(k: int, n: int) -> float:
    return sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n


def exact_mcnemar(b: int, c: int) -> float:
    """Exact conditional (binomial) McNemar, two-sided."""
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * _binom_cdf(min(b, c), n))


def midp_mcnemar(b: int, c: int) -> float:
    """Mid-p McNemar (Fagerland et al. 2013): exact two-sided p minus the point probability."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * _binom_cdf(k, n) - math.comb(n, k) / 2 ** n)


def holm(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * pvals[idx])
        adj[idx] = min(1.0, running)
    return adj.tolist()


def connor_n(p10: float, p01: float, alpha: float, power: float) -> float:
    psi, d = p10 + p01, p01 - p10
    if d == 0 or psi <= d * d:
        return np.nan
    za, zb = Z.inv_cdf(1 - alpha / 2), Z.inv_cdf(power)
    return math.ceil((za * math.sqrt(psi) + zb * math.sqrt(psi - d * d)) ** 2 / d ** 2)


def fleiss_kappa(mat: np.ndarray) -> float:
    """mat: subjects x categories counts, equal raters per subject."""
    if len(mat) == 0:
        return np.nan
    n = mat.sum(1)[0]
    if n < 2 or not (mat.sum(1) == n).all():
        return np.nan
    p_j = mat.sum(0) / mat.sum()
    P_i = ((mat * (mat - 1)).sum(1)) / (n * (n - 1))
    Pe = (p_j ** 2).sum()
    return (P_i.mean() - Pe) / (1 - Pe) if Pe < 1 else np.nan


def weighted_kappa(y1, y2, cats) -> float:
    idx = {c: i for i, c in enumerate(cats)}
    k = len(cats)
    O = np.zeros((k, k))
    for a, b in zip(y1, y2):
        O[idx[a], idx[b]] += 1
    if O.sum() == 0:
        return np.nan
    W = np.array([[(i - j) ** 2 / (k - 1) ** 2 for j in range(k)] for i in range(k)])
    E = np.outer(O.sum(1), O.sum(0)) / O.sum()
    return 1 - (W * O).sum() / (W * E).sum() if (W * E).sum() else np.nan


def cohen_kappa(y1, y2, cats) -> float:
    """Unweighted Cohen kappa for two raters over the categories `cats`."""
    idx = {c: i for i, c in enumerate(cats)}
    O = np.zeros((len(cats), len(cats)))
    for x, y in zip(y1, y2):
        O[idx[x], idx[y]] += 1
    n = O.sum()
    if n == 0:
        return np.nan
    po, pe = np.trace(O) / n, (O.sum(1) * O.sum(0)).sum() / n ** 2
    return (po - pe) / (1 - pe) if pe < 1 else np.nan


def expert_tables(ex: pd.DataFrame, ref: pd.DataFrame, pr: pd.DataFrame, primary_run: int,
                  alpha: float) -> pd.DataFrame:
    """Exploratory: expert (photo only) vs mask reference, and vs each model x prompt."""
    cats = ["none", "autolytic_or_enzymatic", "sharp_or_surgical"]
    e = ex.merge(ref[["image_uid", "role", "debridement_indicated", "debridement_type"]], on="image_uid")
    e["analysis_set"] = e["role"].map({"primary": "primary", "secondary": "exploratory_secondary"})
    in_run = set(pr["image_uid"])
    rows = []
    for scope, d0 in [("all_reviewed", e), ("images_in_this_subset", e[e["image_uid"].isin(in_run)])]:
        for aset in ["primary", "exploratory_secondary"]:
            d = d0[(d0["analysis_set"] == aset) & d0["debridement_indicated"].notna()]
            t = d[d["debridement_type"].isin(cats) & d["expert_debridement_type"].isin(cats)]
            yi, xi = d["debridement_indicated"].astype(int), d["expert_debridement_indicated"].astype(int)
            rows.append({"comparison": "expert_vs_mask_reference", "scope": scope, "analysis_set": aset,
                         "model": None, "prompt": None, "n": len(d),
                         "agreement_indicated": float((yi == xi).mean()) if len(d) else np.nan,
                         "kappa_indicated": cohen_kappa(yi, xi, [0, 1]),
                         "expert_yes": int(xi.sum()), "reference_yes": int(yi.sum()),
                         "n_type": len(t),
                         "agreement_type": float((t.debridement_type == t.expert_debridement_type).mean()) if len(t) else np.nan,
                         "kappa_type": cohen_kappa(t.debridement_type, t.expert_debridement_type, cats),
                         "weighted_kappa_type": weighted_kappa(t.debridement_type, t.expert_debridement_type, cats)})
    p1 = pr[(pr["run"] == primary_run) & (pr["status"] == "V")].merge(e, on="image_uid")
    n_all = pr[pr["run"] == primary_run].merge(e[["image_uid"]], on="image_uid") \
        .groupby(["analysis_set", "model_name", "prompt"]).size()
    for (aset, mname, p), d in p1.groupby(["analysis_set_x", "model_name", "prompt"]):
        d = d[d["pred_debridement_indicated"].notna()]
        x, y = d["expert_debridement_indicated"].astype(int), d["pred_debridement_indicated"].astype(int)
        tp, tn = int(((x == 1) & (y == 1)).sum()), int(((x == 0) & (y == 0)).sum())
        pos, neg = int((x == 1).sum()), int((x == 0).sum())
        t = d[d["pred_debridement_type"].isin(cats) & d["expert_debridement_type"].isin(cats)]
        r = {"comparison": "llm_vs_expert", "scope": "images_in_this_subset", "analysis_set": aset,
             "model": mname, "prompt": p, "n": len(d),
             "n_run1_calls_incl_nonvalid": int(n_all.get((aset, mname, p), 0)),
             "agreement_indicated": float((x == y).mean()) if len(d) else np.nan,
             "kappa_indicated": cohen_kappa(x, y, [0, 1]),
             "sensitivity_vs_expert": tp / pos if pos else np.nan,
             "specificity_vs_expert": tn / neg if neg else np.nan,
             "n_type": len(t),
             "agreement_type": float((t.expert_debridement_type == t.pred_debridement_type).mean()) if len(t) else np.nan,
             "kappa_type": cohen_kappa(t.expert_debridement_type, t.pred_debridement_type, cats),
             "weighted_kappa_type": weighted_kappa(t.expert_debridement_type, t.pred_debridement_type, cats)}
        r["se_lo"], r["se_hi"] = wilson(tp, pos, alpha)
        r["sp_lo"], r["sp_hi"] = wilson(tn, neg, alpha)
        rows.append(r)
    out = pd.DataFrame(rows)
    out.insert(0, "note", "EXPLORATORY: single expert, photo only; not the primary reference; no multiplicity adjustment")
    return out


def cluster_boot(groups: np.ndarray, stat, reps: int, seed: int) -> tuple[float, float]:
    """Percentile 95% CI, resampling patients (groups = array of per-patient objects)."""
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(reps):
        s = rng.integers(0, len(groups), len(groups))
        v = stat(groups[s])
        if not np.isnan(v):
            vals.append(v)
    return tuple(np.percentile(vals, [2.5, 97.5])) if vals else (np.nan, np.nan)


def cluster_boot_q(groups: np.ndarray, stat, reps: int, seed: int, qs: list[float]) -> tuple[list[float], float]:
    """Same draws as cluster_boot (same seed): percentiles qs (0-100) and the bootstrap SD."""
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(reps):
        s = rng.integers(0, len(groups), len(groups))
        v = stat(groups[s])
        if not np.isnan(v):
            vals.append(v)
    if not vals:
        return [np.nan] * len(qs), np.nan
    return list(np.percentile(vals, qs)), float(np.std(vals, ddof=1))


# --------------------------------------------------------------- predictions
def image_level_predictions(df: pd.DataFrame, pred_col: str, mode: str, primary_run: int) -> pd.DataFrame:
    """One prediction per image x model x prompt.
    mode 'run1'    : the pre-specified run; non-V status -> NaN prediction (handled by policy)
    mode 'majority': value given by >=2 of 3 valid runs; otherwise NaN"""
    if mode == "run1":
        d = df[df["run"] == primary_run].copy()
        d["pred"] = np.where(d["status"] == "V", d[pred_col], np.nan)
        return d[["image_uid", "model_name", "prompt", "pred"]]
    v = df.assign(p=np.where(df["status"] == "V", df[pred_col], np.nan))
    g = v.groupby(["image_uid", "model_name", "prompt"])["p"]
    n1 = g.apply(lambda x: (x == 1).sum())
    n0 = g.apply(lambda x: (x == 0).sum())
    pred = pd.Series(np.where(n1 >= 2, 1.0, np.where(n0 >= 2, 0.0, np.nan)), index=n1.index)
    return pred.rename("pred").reset_index()


def correctness(pred: pd.Series, ref: pd.Series, policy: str) -> pd.Series:
    c = (pred == ref).astype(float)
    c[pred.isna()] = 0.0 if policy == "incorrect" else np.nan
    c[ref.isna()] = np.nan
    return c


# ------------------------------------------------------------------------ main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config_V8.yaml")
    ap.add_argument("--subset", choices=["pilot", "main", "all"], default="all",
                    help="pilot images only, non-pilot images only, or all")
    args = ap.parse_args()
    cfg_path = Path(args.config).resolve()
    base = cfg_path.parent
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    A = cfg["analysis"]
    reps, seed, alpha = A["bootstrap_reps"], cfg["seed"], A["alpha"]
    out_dir = base / cfg["paths"]["results_dir"] / args.subset
    out_dir.mkdir(parents=True, exist_ok=True)

    ref = pd.read_csv(base / cfg["paths"]["reference_csv"])
    pr = pd.read_csv(base / cfg["paths"]["parsed_csv"])
    if args.subset != "all":
        pr = pr[pr["in_pilot"] == (1 if args.subset == "pilot" else 0)]
    # roles: only primary enters the primary analysis; secondary is exploratory
    role = ref.set_index("image_uid")["role"]
    pr = pr.assign(analysis_set=pr["image_uid"].map(role).map(
        {"primary": "primary", "secondary": "exploratory_secondary"}))
    n_drop = int(pr["analysis_set"].isna().sum())
    if n_drop:
        print(f"[warn] {n_drop} parsed calls are for images without a primary/secondary role: left out")
        pr = pr[pr["analysis_set"].notna()]
    zero, timep = cfg["prompts"][0], cfg["prompts"][1]
    prim_out = A["primary_outcome"]
    sheets: dict[str, pd.DataFrame] = {}

    # ---- response status V/R/H/P
    st = pr.groupby(["analysis_set", "model_name", "prompt", "status"]).size().unstack(fill_value=0)
    for s in "VRHP":
        if s not in st:
            st[s] = 0
    st["calls"] = st[list("VRHP")].sum(axis=1)
    for s in "RHP":
        st[f"{s}_rate"] = st[s] / st["calls"]
    sheets["status"] = st.reset_index()

    # ---- analysis variants: (label, outcome ref col, pred col, mode, policy)
    variants = [("PRIMARY_run1_RHPwrong", prim_out, f"pred_{prim_out}", "run1", "incorrect"),
                ("SENS_run1_RHPexcluded", prim_out, f"pred_{prim_out}", "run1", "exclude")]
    if A.get("majority_of_runs_sensitivity", True):
        variants += [("SENS_majority3_RHPwrong", prim_out, f"pred_{prim_out}", "majority", "incorrect"),
                     ("SENS_majority3_RHPexcluded", prim_out, f"pred_{prim_out}", "majority", "exclude")]
    for col in [c for c in ref.columns if c.startswith("nonviable_present_")]:
        variants.append((f"SENS_threshold_{col.split('_')[-1]}", col, "pred_nonviable_present", "run1", "incorrect"))
    for o in A["outcomes"]:
        if o != prim_out:
            variants.append((f"SECONDARY_{o}", o, f"pred_{o}", "run1", "incorrect"))

    is_prim = ref["role"] == "primary"
    subgroups = [("all", lambda r: r["role"] == "primary")]     # "all" = all primary-role images
    prim_ds = sorted(ref.loc[is_prim, "dataset"].unique())
    if len(prim_ds) > 1:
        subgroups += [(f"dataset={d}", (lambda d: lambda r: (r["role"] == "primary") & (r["dataset"] == d))(d))
                      for d in prim_ds]
    if "heel" in ref and ((ref["heel"] == "yes") & is_prim).any():
        subgroups.append(("heel=yes", lambda r: (r["role"] == "primary") & (r["heel"] == "yes")))
    if (pr["analysis_set"] == "exploratory_secondary").any():
        subgroups.append(("exploratory_secondary", lambda r: r["role"] == "secondary"))

    k_mod = len(cfg["models"])
    simult_level = 1 - alpha / k_mod
    acc_rows, mc_rows = [], []
    for label, ref_col, pred_col, mode, policy in variants:
        ip = image_level_predictions(pr, pred_col, mode, cfg["primary_run"])
        d = ip.merge(ref, on="image_uid", how="left")
        d["c"] = correctness(d["pred"], d[ref_col], policy)
        for sg_name, sg in subgroups:
            ds = d[sg(d)]
            # accuracy table (primary set, its subgroups, and the exploratory set)
            for (mname, p), sub in ds.groupby(["model_name", "prompt"]):
                s = sub[sub["c"].notna()]
                n, k = len(s), int(s["c"].sum())
                pos, neg = s[s[ref_col] == 1], s[s[ref_col] == 0]
                tp, tn = int(pos["c"].sum()), int(neg["c"].sum())
                fp, fn = len(neg) - tn, len(pos) - tp
                pp, pn = tp + fp, tn + fn
                r = {"analysis": label, "subgroup": sg_name, "model": mname, "prompt": p, "n": n,
                     "prevalence": len(pos) / n if n else np.nan,
                     "accuracy": k / n if n else np.nan,
                     "sensitivity": tp / len(pos) if len(pos) else np.nan,
                     "specificity": tn / len(neg) if len(neg) else np.nan,
                     "PPV": tp / pp if pp else np.nan, "NPV": tn / pn if pn else np.nan}
                for nm, (kk, nn) in {"acc": (k, n), "se": (tp, len(pos)), "sp": (tn, len(neg)),
                                     "ppv": (tp, pp), "npv": (tn, pn)}.items():
                    r[f"{nm}_lo"], r[f"{nm}_hi"] = wilson(kk, nn, alpha)
                acc_rows.append(r)
            # paired comparison TIME vs zero-shot
            for mname, sub in ds.groupby("model_name"):
                z = sub[sub["prompt"] == zero].set_index("image_uid")
                t = sub[sub["prompt"] == timep].set_index("image_uid")
                ids = z.index.intersection(t.index)
                pair = pd.DataFrame({"cz": z.loc[ids, "c"], "ct": t.loc[ids, "c"],
                                     "pid": z.loc[ids, "patient_id"]}).dropna()
                n = len(pair)
                b = int(((pair.ct == 1) & (pair.cz == 0)).sum())   # TIME correct only
                c = int(((pair.ct == 0) & (pair.cz == 1)).sum())   # zero-shot correct only
                if n:
                    grp = np.array([g[["ct", "cz"]].values for _, g in pair.groupby("pid")], dtype=object)
                    (lo, hi, slo, shi), bse = cluster_boot_q(
                        grp, lambda gs: (sum(x[:, 0].sum() for x in gs) - sum(x[:, 1].sum() for x in gs)) /
                        sum(len(x) for x in gs), reps, seed,
                        [100 * alpha / 2, 100 * (1 - alpha / 2), 100 * alpha / k_mod / 2, 100 * (1 - alpha / k_mod / 2)])
                else:
                    lo = hi = slo = shi = bse = np.nan
                mc_rows.append({"analysis": label, "subgroup": sg_name, "model": mname, "n_pairs": n,
                                "n_patients": pair["pid"].nunique() if n else 0,
                                "acc_zero_shot": pair.cz.mean() if n else np.nan,
                                "acc_time": pair.ct.mean() if n else np.nan,
                                "diff_time_minus_zero": (b - c) / n if n else np.nan,
                                "diff_ci_lo": lo, "diff_ci_hi": hi,
                                "diff_simult_ci_lo": slo, "diff_simult_ci_hi": shi, "boot_se": bse,
                                "b_time_only": b, "c_zero_only": c,
                                "p_midp_mcnemar": midp_mcnemar(b, c),
                                "p_exact_mcnemar": exact_mcnemar(b, c)})
    sheets["accuracy"] = pd.DataFrame(acc_rows)
    mc = pd.DataFrame(mc_rows)
    mc["p_holm_midp"] = np.nan
    for (label, sg), idx in mc.groupby(["analysis", "subgroup"]).groups.items():
        if label.startswith(("PRIMARY", "SENS")) and sg != "exploratory_secondary":
            mc.loc[idx, "p_holm_midp"] = holm(mc.loc[idx, "p_midp_mcnemar"].tolist())
    mc.insert(0, "role", np.where(mc.analysis.str.startswith(("PRIMARY", "SENS")),
                                  "SECONDARY hypothesis test (primary framing = estimation, see primary_estimation)",
                                  "secondary outcome"))
    sheets["mcnemar_secondary"] = mc

    # ---- sample size from observed discordance (primary analysis, primary-role images)
    k_models = len(cfg["models"])
    n_avail = int(((ref["role"] == "primary") & ref[prim_out].notna()).sum())
    ss = []
    for _, r in mc[(mc.analysis.str.startswith("PRIMARY")) & (mc.subgroup == "all")].iterrows():
        pb, pc = (r.b_time_only / r.n_pairs, r.c_zero_only / r.n_pairs) if r.n_pairs else (np.nan, np.nan)
        for lab, a in [("alpha_0.05_one_primary_model", alpha), (f"alpha_holm_worst_{k_models}", alpha / k_models)]:
            ss.append({"model": r.model, "alpha": lab, "p_time_only": pb, "p_zero_only": pc,
                       "n_required": connor_n(pc, pb, a, A["power_target"]),
                       "n_available_primary_datasets": n_avail})
    sheets["sample_size_connor_info"] = pd.DataFrame(ss)

    # ---- PRIMARY (framing = estimation): paired accuracy difference + cluster-bootstrap CIs
    framing = A.get("primary_framing", "hypothesis_test")
    pe = mc[mc.analysis.str.startswith("PRIMARY") & (mc.subgroup == "all")]
    sheets_first = {"primary_estimation": pd.DataFrame({
        "framing": framing, "outcome": prim_out, "model": pe.model,
        "estimand": "accuracy TIME - accuracy zero-shot (run 1, R/H/P = incorrect)",
        "n_images": pe.n_pairs, "n_patients": pe.n_patients,
        "acc_zero_shot": pe.acc_zero_shot, "acc_time": pe.acc_time, "diff_time_minus_zero": pe.diff_time_minus_zero,
        "ci95_lo": pe.diff_ci_lo, "ci95_hi": pe.diff_ci_hi,
        f"ci{100 * simult_level:.2f}_simultaneous_lo": pe.diff_simult_ci_lo,
        f"ci{100 * simult_level:.2f}_simultaneous_hi": pe.diff_simult_ci_hi,
        "ci_method": f"patient-cluster percentile bootstrap, {reps} reps, seed {seed}; simultaneous = "
                     f"Bonferroni over {k_mod} models"})}

    # ---- precision expected at n = all primary images, from the observed discordance
    z95, zs = Z.inv_cdf(1 - alpha / 2), Z.inv_cdf(1 - alpha / k_mod / 2)
    prec = []
    for _, r in pe.iterrows():
        n0 = r.n_pairs
        p10, p01 = (r.c_zero_only / n0, r.b_time_only / n0) if n0 else (np.nan, np.nan)
        var1 = p10 + p01 - (p01 - p10) ** 2              # variance of one paired difference
        se_iid_pilot = math.sqrt(var1 / n0) if n0 else np.nan
        deff = (r.boot_se / se_iid_pilot) ** 2 if se_iid_pilot and se_iid_pilot > 0 else np.nan
        se_n = math.sqrt(var1 / n_avail) if n_avail else np.nan
        prec.append({"model": r.model, "n_pilot": n0, "discordant_time_only": r.b_time_only,
                     "discordant_zero_only": r.c_zero_only, "var_per_image": var1, "n_planned": n_avail,
                     "halfwidth95_iid": z95 * se_n, f"halfwidth{100 * simult_level:.2f}_iid": zs * se_n,
                     "design_effect_pilot": deff,
                     "halfwidth95_with_deff": z95 * se_n * math.sqrt(deff) if deff == deff else np.nan,
                     f"halfwidth{100 * simult_level:.2f}_with_deff":
                         zs * se_n * math.sqrt(deff) if deff == deff else np.nan,
                     "note": "from pilot discordance (few discordant pairs: rough guide only); "
                             "deff = (cluster-bootstrap SE / iid SE)^2 in the pilot"})
    sheets["precision"] = pd.DataFrame(prec)

    # ---- repeatability: Fleiss kappa over runs (valid answers only) + cluster bootstrap CI
    fk = []
    pid = ref.set_index("image_uid")["patient_id"]
    for (aset, mname, p), sub in pr[pr["status"] == "V"].groupby(["analysis_set", "model_name", "prompt"]):
        for o in A["outcomes"]:
            piv = sub.pivot_table(index="image_uid", columns="run", values=f"pred_{o}", aggfunc="first").dropna()
            if piv.shape[1] < 2 or len(piv) == 0:
                continue
            cnt = pd.DataFrame({"n0": (piv == 0).sum(axis=1), "n1": (piv == 1).sum(axis=1),
                                "pid": pid.reindex(piv.index).values})
            grp = np.array([g[["n0", "n1"]].values for _, g in cnt.groupby("pid")], dtype=object)
            lo, hi = cluster_boot(grp, lambda gs: fleiss_kappa(np.vstack(list(gs))), reps, seed)
            fk.append({"analysis_set": aset, "model": mname, "prompt": p, "outcome": o, "n_images_all_runs_valid": len(piv),
                       "runs": piv.shape[1], "fleiss_kappa": fleiss_kappa(cnt[["n0", "n1"]].values),
                       "kappa_ci_lo": lo, "kappa_ci_hi": hi,
                       "pct_identical_all_runs": float((piv.nunique(axis=1) == 1).mean())})
    sheets["fleiss"] = pd.DataFrame(fk)

    # ---- debridement type (3-class ordinal), primary run, valid answers
    cats = ["none", "autolytic_or_enzymatic", "sharp_or_surgical"]
    p1 = pr[(pr["run"] == cfg["primary_run"]) & (pr["status"] == "V")].merge(ref, on="image_uid")
    dt_rows = []
    for (aset, mname, p), s in p1.groupby(["analysis_set", "model_name", "prompt"]):
        s = s[s["debridement_type"].isin(cats) & s["pred_debridement_type"].isin(cats)]
        dt_rows.append({"analysis_set": aset, "model": mname, "prompt": p, "n": len(s),
                        "exact_agreement": (s.debridement_type == s.pred_debridement_type).mean() if len(s) else np.nan,
                        "quadratic_weighted_kappa": weighted_kappa(s.debridement_type, s.pred_debridement_type, cats),
                        "under_call_surgical": int(((s.debridement_type == "sharp_or_surgical") &
                                                    (s.pred_debridement_type != "sharp_or_surgical")).sum()),
                        "debrided_heel_exception": int(((s.get("heel_stable_eschar_exception", 0) == 1) &
                                                        (s.pred_debridement_indicated == 1)).sum())})
    sheets["debridement_type"] = pd.DataFrame(dt_rows)

    # ---- exploratory: single-expert, photo-only debridement judgement (if imported)
    ex_path = base / "inputs" / "expert_debridement_review_V1.csv"
    if ex_path.exists() and not ENABLE_EXPERT:
        print("[expert] expert file found but ENABLE_EXPERT = False: not analysed (not part of this study)")
    if ENABLE_EXPERT and ex_path.exists():
        ex = pd.read_csv(ex_path)
        sheets["exploratory_expert"] = expert_tables(ex, ref, pr, cfg["primary_run"], alpha)
        print(f"[expert] {len(ex)} expert ratings found -> sheet exploratory_expert (exploratory only)")
    else:
        (out_dir / "exploratory_expert_V3.csv").unlink(missing_ok=True)   # no stale expert table

    # ---- settings actually logged (for TRIPOD-LLM / CRF)
    set_cols = ["model_name", "model_id_requested", "model_id_served", "temperature", "top_p",
                "max_output_tokens", "thinking_enabled", "thinking_effort", "thinking_budget_tokens",
                "web_access", "channel"]
    sv = pr[set_cols].astype(str).drop_duplicates()
    q = pr.groupby("model_name")["query_utc"].agg(first_query="min", last_query="max").reset_index()
    sheets["model_settings"] = sv.merge(q, on="model_name")

    sheets = {**sheets_first, **sheets}
    for name, d in sheets.items():
        d.to_csv(out_dir / f"{name}_V4.csv", index=False)
    try:
        with pd.ExcelWriter(out_dir / "results_V4.xlsx") as xw:
            for name, d in sheets.items():
                d.to_excel(xw, sheet_name=name[:31], index=False)
    except ImportError:
        print("openpyxl not installed - CSV only")

    pd.set_option("display.width", 220)
    show = mc[(mc.subgroup == "all") & mc.analysis.str.startswith(("PRIMARY", "SENS"))]
    print(f"Subset: {args.subset}\n\nPRIMARY (estimation): paired accuracy difference, TIME - zero-shot")
    print(sheets["primary_estimation"].drop(columns=["framing", "outcome", "estimand", "ci_method"])
          .round(3).to_string(index=False))
    print("\nExpected precision at n = %d:" % n_avail)
    print(sheets["precision"].drop(columns=["note"]).round(3).to_string(index=False))
    print("\nSECONDARY: McNemar")
    print(show[["analysis", "model", "n_pairs", "acc_zero_shot", "acc_time", "diff_time_minus_zero",
                "diff_ci_lo", "diff_ci_hi", "b_time_only", "c_zero_only", "p_midp_mcnemar",
                "p_exact_mcnemar", "p_holm_midp"]].round(3).to_string(index=False))
    ex = mc[(mc.subgroup == "exploratory_secondary") & mc.analysis.str.startswith("PRIMARY")]
    if len(ex):
        print("\nExploratory only (role == secondary; not part of the primary analysis):")
        print(ex[["model", "n_pairs", "acc_zero_shot", "acc_time", "diff_time_minus_zero",
                  "b_time_only", "c_zero_only"]].round(3).to_string(index=False))
    print("\nResponse status:")
    print(sheets["status"].round(3).to_string(index=False))
    print("\nConnor sample size (information only):")
    print(sheets["sample_size_connor_info"].round(3).to_string(index=False))
    print(f"\nSaved -> {out_dir}")


if __name__ == "__main__":
    main()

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

#!/usr/bin/env python3
"""
check_gemini_models_V1.py
Read Gemini model METADATA only (models.get + models.list); never generates content.
The API key is typed at a hidden prompt, lives only in this process, and is never written to disk.

    python check_gemini_models_V1.py

Writes outputs/gemini_models_check_V1.json
"""
import datetime as dt
import getpass
import json
import sys
from pathlib import Path

from google import genai

TARGET = "gemini-3.5-flash"
OUT = Path(__file__).resolve().parent / "outputs" / "gemini_models_check_V1.json"


def info(m) -> dict:
    return {"name": m.name, "version": m.version, "display_name": m.display_name,
            "description": (m.description or "")[:300],
            "supported_actions": m.supported_actions,
            "input_token_limit": m.input_token_limit, "output_token_limit": m.output_token_limit}


def main() -> None:
    key = getpass.getpass("GOOGLE_API_KEY (hidden): ").strip()
    if not key:
        sys.exit("No key entered; nothing was sent.")

    def safe_error(e: Exception) -> str:
        return f"{type(e).__name__}: {e}".replace(key, "[REDACTED]")[:600]

    client = genai.Client(api_key=key)
    res = {"checked_utc": dt.datetime.now(dt.timezone.utc).isoformat(), "target": TARGET,
           "get": None, "get_error": None, "flash_models": [], "list_error": None}
    try:
        res["get"] = info(client.models.get(model=TARGET))
    except Exception as e:
        res["get_error"] = safe_error(e)
    try:
        res["flash_models"] = [info(m) for m in client.models.list() if "flash" in (m.name or "").lower()]
    except Exception as e:
        res["list_error"] = safe_error(e)

    print(f"\nmodels.get({TARGET}):", json.dumps(res["get"], ensure_ascii=False) if res["get"] else res["get_error"])
    print(f"\nmodels.list, name contains 'flash': {len(res['flash_models'])}", res["list_error"] or "")
    for m in res["flash_models"]:
        print(f"- {m['name']} | version={m['version']} | {m['display_name']} | {m['description'][:100]}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=2).replace(key, "[REDACTED]"), encoding="utf-8")
    print(f"\nSaved -> {OUT}")


if __name__ == "__main__":
    main()

# TIME-structured vs zero-shot prompting of multimodal LLMs
# for non-viable tissue identification in chronic wound images
# Config V8 (2026-12-04): = V7 + analysis.primary_framing: estimation (PI decision 2026-12-04 after pilot): primary = paired accuracy difference + 95% CI; McNemar mid-p + Holm become secondary.
# Edit this file only; scripts read everything from here. Prompts unchanged from V1.

study_id: time_prompt_pilot
seed: 20261203

paths:
  prompts_file: prompts_V1.md
  reference_csv: outputs/reference_V2.csv
  raw_jsonl: outputs/raw_responses_V2.jsonl
  parsed_csv: outputs/parsed_responses_V2.csv
  pilot_list_csv: outputs/pilot_images_V2.csv
  results_dir: outputs/results_V2
  # PI review of heel location / stable dry eschar (template created by build_reference_V2.py)
  heel_review_csv: inputs/heel_eschar_review_V2.csv
  # written by smoke_test_V2.py: settings each API actually accepted (overrides config)
  model_lock: outputs/model_lock_V2.yaml
  smoke_test_log: outputs/smoke_test_V2.jsonl

# ---------------------------------------------------------------------------
# Datasets
#   role: primary   -> used for primary outcome (needs necrosis AND slough labels)
#         secondary -> used only for outcomes its labels support
#         off       -> ignored
# ---------------------------------------------------------------------------
datasets:
  LUTSeg:
    role: primary
    licence: CC BY 4.0
    # Download on your computer (Hugging Face):
    #   python -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='ksanchez84/LUTSeg', repo_type='dataset', local_dir='data/LUTSeg')"
    root: data/LUTSeg
    images_dir: Images
    masks_dir: Masks            # single-channel tissue IDs (NOT Masks_RGB)
    metadata_jsonl: metadata.jsonl
    mask_format: index
    class_map:                  # mask ID -> canonical class
      0: background
      1: epithelial
      2: slough
      3: granulation
      4: necrosis
      5: other
      255: ignore
    has_labels: [necrosis, slough]

  LUTSeg_examples:
    role: primary
    licence: CC BY 4.0
    # 13 example images (3 patients) from github.com/carlosh93/TiSage (commit e60de98), already in data/
    # Same images as part of full LUTSeg -> skipped automatically once data/LUTSeg is downloaded
    root: data/LUTSeg_examples
    images_dir: Images
    masks_dir: Masks
    mask_format: index
    skip_if_present: LUTSeg
    class_map:
      0: background
      1: epithelial
      2: slough
      3: granulation
      4: necrosis
      5: other
      255: ignore
    has_labels: [necrosis, slough]

  WoundTissue:
    role: "secondary"           # exploratory only (PI 2026-12-03): all 13 public images are wound cut-outs on a blue background
    licence: CC BY-NC-SA 4.0 (non-commercial research only)
    # git clone https://github.com/akabircs/WoundTissue data/WoundTissue
    # NOTE: public repo contains only 13 of the 147 images described in the paper.
    root: data/WoundTissue
    images_dir: image
    masks_dir: label
    mask_format: rgb
    colour_map:                 # RGB -> canonical class (nearest colour within tolerance)
      "0,0,255": background
      "255,0,0": granulation
      "255,255,0": slough
      "255,255,255": other      # maceration
      "0,0,0": necrosis
      "135,206,235": other      # tendon (sky blue; exact value unverified)
      "255,200,124": other      # bone (cream)
    colour_tolerance: 40
    has_labels: [necrosis, slough]

  DFUTissue:
    role: "off"                 # no necrosis/eschar labels in public masks; switch to "secondary" for slough-only analysis
    licence: not stated in repository - confirm with authors before use
    # git clone https://github.com/uwm-bigdata/DFUTissueSegNet  (use DFUTissue/Labeled/Original)
    root: data/DFUTissueSegNet/DFUTissue/Labeled/Original
    images_dir: Images          # sub-folders Test/ and TrainVal/ are searched recursively
    masks_dir: Annotations
    mask_format: index
    class_map:
      0: background
      1: slough                 # fibrin
      2: granulation
      3: other                  # callus
    has_labels: [slough]

# ---------------------------------------------------------------------------
# Reference-standard rules (pre-specified; change BEFORE running the main study)
# All percentages are % of wound area (= all non-background, non-ignore pixels)
# ---------------------------------------------------------------------------
reference_rules:
  presence_threshold_pct: 1.0             # tissue "present" if >= this % of wound area
  sensitivity_thresholds_pct: [0.0001, 5.0]  # >0% and >=5% sensitivity analyses
  debridement:
    indicated_if_nonviable_pct_ge: 1.0    # any non-viable tissue -> debridement indicated
    surgical_if_necrosis_pct_ge: 1.0      # any necrosis/eschar -> sharp/surgical
    surgical_if_nonviable_pct_ge: 50.0    # or non-viable >= 50% -> sharp/surgical  [[ตรวจ]] threshold set by investigator, no guideline source yet
    # NPIAP/EPUAP/PPPIA 2019: do not debride stable, hard, dry eschar on the heel
    # (or ischaemic limb) when infection is not suspected. Masks cannot show this,
    # so the PI marks it per image in paths.heel_review_csv:
    #   heel = yes | no | unknown ; stable_dry_eschar = yes | no | not_assessable
    # heel == yes AND stable_dry_eschar == yes -> debridement_indicated = 0, type = none
    heel_stable_eschar_exception: true
  # wound location from dataset metadata (keys containing these words), used for heel subgroup
  location_metadata_keys: [location, site, anatomic, body_part]

# ---------------------------------------------------------------------------
# Models: fill in exact model IDs/versions before running.
# API keys are read from environment variables only:
#   OPENAI_API_KEY, ANTHROPIC_API_KEY, GOOGLE_API_KEY (or GEMINI_API_KEY)
# temperature / top_p: null = do not send (provider default; logged as "default")
# thinking: enabled true/false; effort (OpenAI reasoning_effort) or budget_tokens
#   (Anthropic / Gemini thinking budget). Anthropic requires temperature unset when thinking is on.
# Web access/tools are never enabled by the script (logged as web_access=off).
# ---------------------------------------------------------------------------
# Models chosen 2026-12-03 (PI). Run smoke_test_V2.py first: 1 call per model, records the
# version string served and whether temperature is accepted (else provider default).
# Lock these IDs for the whole study.
# API budget: ~5,000 THB. Calls: pilot 540 + main 2,232 (124 non-pilot images x 3 x 2 x 3) = 2,772.
# Pilot outputs are reused in the main run only if prompts are unchanged (checked by prompt hash);
# otherwise pilot images are re-run automatically.
models:
  - name: chatgpt
    provider: openai            # openai | anthropic | google | mock
    model_id: "gpt-6.2-sol"     # stable, image input (official docs checked 2026-12-03); $2 / $10 per 1M tokens
    temperature: null           # API accepts only default (smoke 2026-12-03)
    top_p: null
    max_output_tokens: 4000
    min_interval_s: 1            # min seconds between starts of calls to this model (run_pilot_V3)
    thinking: {enabled: null, effort: null, budget_tokens: null}    # provider default reasoning; logged
  - name: claude
    provider: anthropic
    model_id: "claude-sonnet-5-5"   # stable, image input; $2 / $10 per 1M tokens
    temperature: null           # anthropic SDK has no temperature kwarg; provider default
    top_p: null
    max_output_tokens: 4000
    min_interval_s: 1            # min seconds between starts of calls to this model (run_pilot_V3)
    # adaptive thinking is the model default (cannot be disabled except "between_tools");
    # effort "high" = Sonnet 5.5 default, sent explicitly so it is logged
    thinking: {enabled: true, effort: high, budget_tokens: null}
  - name: gemini
    provider: google
    model_id: "gemini-3.8-flash"    # stable GA 2026-09-02 (3.5-flash deprecated 2026-10-08, redirected to 3.6); price [[ตรวจ]]
    temperature: null           # PI decision 2026-12-03: provider default for all 3 models
    top_p: null
    max_output_tokens: 4000
    min_interval_s: 6            # ~10 requests/min; free tier also has a daily cap (20/day seen 2026-12-04)
    thinking: {enabled: null, effort: null, budget_tokens: null}    # provider default thinking; logged

prompts: [zero_shot, time_structured]
runs_per_condition: 3          # run 1 = pre-specified primary; runs 1-3 for Fleiss kappa
primary_run: 1

pilot:
  n_images: 30
  stratify_by: dataset
  max_image_side_px: 1568      # downscale larger images before sending
  sleep_between_calls_s: 1.0
  max_retries: 4

analysis:
  primary_outcome: nonviable_present
  outcomes: [nonviable_present, necrosis_present, slough_present, debridement_indicated]
  # Response status: V valid | R refusal/no answer | H hedged/unclear | P parse failure
  # Primary: R/H/P counted as wrong. Sensitivity: R/H/P excluded.
  parse_failure_policy: incorrect   # incorrect (primary) | exclude (sensitivity)
  json_trailing_comma_tolerant: true   # strict parse first; if it fails, remove commas before } or ] (outside strings) and retry; logged as json_repaired
  # PI decision 2026-12-04 after pilot: primary framing = estimation (no hypothesis test as primary)
  #   estimand: per model, paired difference in accuracy for nonviable_present, TIME - zero-shot,
  #   run 1, R/H/P = incorrect; 95% CI = patient-cluster percentile bootstrap (bootstrap_reps, seed);
  #   supplementary simultaneous CI 1 - alpha/3 = 98.33% (Bonferroni over 3 models).
  #   McNemar mid-p + Holm (primary_test, multiplicity below) are reported as SECONDARY analyses.
  primary_framing: "estimation"
  primary_test: midp_mcnemar        # sensitivity: exact conditional McNemar
  majority_of_runs_sensitivity: true  # majority-of-3 as sensitivity alongside run 1
  multiplicity: holm                # across models for the primary outcome
  alpha: 0.05
  bootstrap_reps: 2000              # patient-cluster bootstrap for paired difference CI
  power_target: 0.80

#!/usr/bin/env python3
"""
fetch_data_V1.py
Download the full LUTSeg dataset (Hugging Face) into data/LUTSeg and write a
data manifest (source, licence, revision, SHA-256 per file) for all datasets in data/.

Run on your own computer (Hugging Face is not reachable from the cloud workspace):
    pip install huggingface_hub
    python fetch_data_V1.py                 # download LUTSeg + write manifest
    python fetch_data_V1.py --manifest-only # only (re)write manifest
"""
from __future__ import annotations

import argparse
import csv
import hashlib
from pathlib import Path

BASE = Path(__file__).resolve().parent
DATA = BASE / "data"

SOURCES = {
    "LUTSeg": {"url": "https://huggingface.co/datasets/ksanchez84/LUTSeg",
               "licence": "CC BY 4.0", "revision": None},
    "LUTSeg_examples": {"url": "https://github.com/carlosh93/TiSage (LUTSeg/examples)",
                        "licence": "CC BY 4.0",
                        "revision": "e60de980f5cd737d4539dc3a953818a35b0465f2"},
    "WoundTissue": {"url": "https://github.com/akabircs/WoundTissue",
                    "licence": "CC BY-NC-SA 4.0",
                    "revision": "557d2f431769f002876776c3693b7a4c49286964"},
}


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_lutseg() -> str:
    from huggingface_hub import snapshot_download, HfApi
    rev = HfApi().dataset_info("ksanchez84/LUTSeg").sha  # pin the exact revision used
    snapshot_download(repo_id="ksanchez84/LUTSeg", repo_type="dataset",
                      revision=rev, local_dir=str(DATA / "LUTSeg"))
    return rev


def write_manifest() -> Path:
    out = BASE / "outputs" / "data_manifest_V1.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for ds, meta in SOURCES.items():
        root = DATA / ds
        if not root.exists():
            continue
        for p in sorted(root.rglob("*")):
            if p.is_file() and ".cache" not in p.parts:
                rows.append({"dataset": ds, "file": str(p.relative_to(DATA)),
                             "bytes": p.stat().st_size, "sha256": sha256(p),
                             "source": meta["url"], "revision": meta["revision"] or "",
                             "licence": meta["licence"]})
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Manifest: {len(rows)} files -> {out}")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest-only", action="store_true")
    a = ap.parse_args()
    if not a.manifest_only:
        rev = download_lutseg()
        SOURCES["LUTSeg"]["revision"] = rev
        print(f"LUTSeg downloaded at revision {rev}")
    write_manifest()

#!/usr/bin/env python3
"""
import_heel_review_V1.py
Copy the PI's answers from the review workbook into inputs/heel_eschar_review_V2.csv.
Only rows listed in the workbook are updated. No API calls; the build is NOT run.

    python import_heel_review_V1.py
    python import_heel_review_V1.py --xlsx FILE --csv FILE   # e.g. to test on copies

Nothing is written unless every row is valid: heel and stable_dry_eschar from the dropdown
lists, reviewer filled in, 30 known and unique image_uid. The old CSV is backed up first.
"""
import argparse
import datetime as dt
import shutil
import sys
from pathlib import Path

import pandas as pd
from openpyxl import load_workbook

BASE = Path(__file__).resolve().parent
HEEL = {"yes", "no", "unknown"}
ESCHAR = {"yes", "no", "not_assessable"}
N_EXPECTED = 30

ap = argparse.ArgumentParser()
ap.add_argument("--xlsx", default=str(BASE / "inputs" / "heel_eschar_review_20261203_V1.xlsx"))
ap.add_argument("--csv", default=str(BASE / "inputs" / "heel_eschar_review_V2.csv"))
a = ap.parse_args()
csv_path = Path(a.csv)

ws = load_workbook(a.xlsx, data_only=True)["review"]
head = [c.value for c in ws[1]]
col = {k: head.index(k) for k in ("image_uid", "heel", "stable_dry_eschar", "reviewer", "note")}
text = lambda v: "" if v is None else str(v).strip()  # noqa: E731
rows = []
for n, r in enumerate(ws.iter_rows(min_row=2, values_only=True), 2):
    if text(r[col["image_uid"]]):
        rows.append({"row": n, **{k: text(r[i]) for k, i in col.items()}})

df = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
known, problems, seen = set(df["image_uid"]), [], set()
if len(rows) != N_EXPECTED:
    problems.append(f"workbook has {len(rows)} image rows, expected {N_EXPECTED}")
for r in rows:
    r["heel"], r["stable_dry_eschar"] = r["heel"].lower(), r["stable_dry_eschar"].lower()
    tag = f"row {r['row']} ({r['image_uid']})"
    if r["image_uid"] not in known:
        problems.append(f"{tag}: image_uid not in {csv_path.name}")
    if r["image_uid"] in seen:
        problems.append(f"{tag}: duplicate image_uid")
    seen.add(r["image_uid"])
    if r["heel"] not in HEEL:
        problems.append(f"{tag}: heel = {r['heel'] or 'blank'!r}, allowed {sorted(HEEL)}")
    if r["stable_dry_eschar"] not in ESCHAR:
        problems.append(f"{tag}: stable_dry_eschar = {r['stable_dry_eschar'] or 'blank'!r}, allowed {sorted(ESCHAR)}")
    if not r["reviewer"]:
        problems.append(f"{tag}: reviewer is blank")
if problems:
    sys.exit(f"NOT imported, {len(problems)} problem(s):\n- " + "\n- ".join(problems))

backup = csv_path.with_name(f"{csv_path.stem}_before_import_{dt.datetime.now():%Y%m%d_%H%M%S}.csv")
shutil.copy2(csv_path, backup)
df = df.set_index("image_uid")
for r in rows:
    for k in ("heel", "stable_dry_eschar", "reviewer", "note"):
        df.loc[r["image_uid"], k] = r[k]
df.reset_index().to_csv(csv_path, index=False, encoding="utf-8")
exc = sum(r["heel"] == "yes" and r["stable_dry_eschar"] == "yes" for r in rows)
print(f"Backup  -> {backup}\nUpdated {len(rows)} rows -> {csv_path}")
print(f"heel=yes and stable_dry_eschar=yes (debridement -> none): {exc}")
print("\nNow rebuild the reference:\n    python build_reference_V2.py --config config_V8.yaml")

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

#!/usr/bin/env python3
"""
make_manuscript_tables_V1.py
Markdown tables for the manuscript, read from the analysis outputs (analyze_pilot_V4.py --subset all),
the reference and the parsed responses. No API calls; nothing is recomputed except
(a) descriptive statistics of the reference, (b) debridement-type confusion matrices and a
patient-cluster bootstrap 95% CI for the quadratic-weighted kappa (same reps/seed as the analysis),
(c) token/latency summaries. Numbers to 3 decimals.

    python make_manuscript_tables_V1.py [--config config_V8.yaml] [--subset all] [--out FILE]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

import analyze_pilot_V4 as an

BASE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("--config", default="config_V8.yaml")
ap.add_argument("--subset", default="all")
ap.add_argument("--out", default=str(BASE / "outputs" / "manuscript_tables_20261204_V1.md"))
a = ap.parse_args()
cfg = yaml.safe_load((BASE / a.config).read_text(encoding="utf-8"))
A = cfg["analysis"]
R = BASE / cfg["paths"]["results_dir"] / a.subset
ref = pd.read_csv(BASE / cfg["paths"]["reference_csv"])
pr = pd.read_csv(BASE / cfg["paths"]["parsed_csv"])
pr = pr[pr["image_uid"].isin(ref["image_uid"])]
role = ref.set_index("image_uid")["role"]
pr["analysis_set"] = pr["image_uid"].map(role)
T = lambda n: pd.read_csv(R / f"{n}_V4.csv")  # noqa: E731
CATS = ["none", "autolytic_or_enzymatic", "sharp_or_surgical"]
out = []


def f3(x):
    return "" if pd.isna(x) else f"{x:.3f}"


def ci(lo, hi):
    return "" if pd.isna(lo) else f"{lo:.3f} to {hi:.3f}"


def md(df):
    cols = list(df.columns)
    rows = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    rows += ["| " + " | ".join(str(v) for v in r) + " |" for r in df.astype(object).fillna("").values]
    return "\n".join(rows)


def add(title, df, note=None):
    out.append(f"\n### {title}\n")
    if note:
        out.append(note + "\n")
    out.append(md(df))


def medq(x):
    q = np.percentile(x, [50, 25, 75])
    return f"{q[0]:.3f} ({q[1]:.3f}-{q[2]:.3f})"


# 1. dataset
rows = []
for name, d in [("Primary (LUTSeg)", ref[ref.role == "primary"]), ("Exploratory (WoundTissue)", ref[ref.role == "secondary"])]:
    n = len(d)
    known = d["patient_id_known"].astype(bool).all()
    rows.append({"set": name, "images": n, "patients": d.patient_id.nunique() if known else f"unknown ({d.patient_id.nunique()} image clusters)",
                 "non-viable >=1%": f"{int(d.nonviable_present.sum())} ({d.nonviable_present.mean():.3f})",
                 "necrosis >=1%": f"{int(d.necrosis_present.sum())} ({d.necrosis_present.mean():.3f})",
                 "slough >=1%": f"{int(d.slough_present.sum())} ({d.slough_present.mean():.3f})",
                 "debridement none / autolytic-enzymatic / sharp-surgical":
                     " / ".join(str(int((d.debridement_type == c).sum())) for c in CATS),
                 "% necrosis median (IQR)": medq(d.necrosis_pct), "% slough median (IQR)": medq(d.slough_pct),
                 "heel-eschar exception applied": int(d.heel_stable_eschar_exception.sum())})
add("1. Reference standard: dataset characteristics", pd.DataFrame(rows),
    "Proportions in brackets; % = share of wound area in the mask.")

# 2. status
st = T("status")
rep = pr.groupby(["analysis_set", "model_name", "prompt"])["json_repaired"].sum().rename("json_repaired").reset_index()
rep["analysis_set"] = rep["analysis_set"].map({"primary": "primary", "secondary": "exploratory_secondary"})
st = st.merge(rep, on=["analysis_set", "model_name", "prompt"], how="left")
add("2. Response status, all runs", st[["analysis_set", "model_name", "prompt", "calls", "V", "R", "H", "P", "json_repaired"]],
    "V valid, R refusal/API error, H hedged, P parse failure. json_repaired = valid after the pre-specified trailing-comma repair (config V7).")

# 3. primary estimation
pe = T("primary_estimation")
sl = [c for c in pe.columns if c.endswith("_simultaneous_lo")][0]
sh = sl.replace("_lo", "_hi")
lvl = sl.split("_")[0].replace("ci", "")
add("3. Primary outcome (estimation): paired accuracy difference, TIME - zero-shot, non-viable tissue present",
    pd.DataFrame({"model": pe.model, "images": pe.n_images, "patients": pe.n_patients,
                  "accuracy zero-shot": pe.acc_zero_shot.map(f3), "accuracy TIME": pe.acc_time.map(f3),
                  "difference": pe.diff_time_minus_zero.map(f3), "95% CI": [ci(x, y) for x, y in zip(pe.ci95_lo, pe.ci95_hi)],
                  f"{lvl}% simultaneous CI": [ci(x, y) for x, y in zip(pe[sl], pe[sh])]}),
    f"Run 1; R/H/P counted as incorrect. {pe.ci_method.iloc[0]}.")

# 4. diagnostic accuracy
acc = T("accuracy")
for o, lab in [(A["primary_outcome"], "PRIMARY_run1_RHPwrong"), ("necrosis_present", "SECONDARY_necrosis_present"),
               ("slough_present", "SECONDARY_slough_present"), ("debridement_indicated", "SECONDARY_debridement_indicated")]:
    d = acc[(acc.analysis == lab) & (acc.subgroup == "all")]
    add(f"4. Diagnostic accuracy, {o} (run 1, primary set)", pd.DataFrame({
        "model": d.model, "prompt": d.prompt, "n": d.n, "prevalence": d.prevalence.map(f3),
        "accuracy (95% CI)": [f"{f3(x)} ({ci(l, h)})" for x, l, h in zip(d.accuracy, d.acc_lo, d.acc_hi)],
        "sensitivity": [f"{f3(x)} ({ci(l, h)})" for x, l, h in zip(d.sensitivity, d.se_lo, d.se_hi)],
        "specificity": [f"{f3(x)} ({ci(l, h)})" for x, l, h in zip(d.specificity, d.sp_lo, d.sp_hi)],
        "PPV": [f"{f3(x)} ({ci(l, h)})" for x, l, h in zip(d.PPV, d.ppv_lo, d.ppv_hi)],
        "NPV": [f"{f3(x)} ({ci(l, h)})" for x, l, h in zip(d.NPV, d.npv_lo, d.npv_hi)]}),
        "Wilson 95% CI; R/H/P counted as incorrect.")

# 5. mcnemar secondary + sensitivity
mc = T("mcnemar_secondary")
d = mc[(mc.subgroup == "all") & mc.analysis.str.startswith(("PRIMARY", "SENS", "SECONDARY"))]
add("5. Secondary: McNemar tests and sensitivity analyses (primary set)", pd.DataFrame({
    "analysis": d.analysis, "model": d.model, "n pairs": d.n_pairs, "acc zero": d.acc_zero_shot.map(f3),
    "acc TIME": d.acc_time.map(f3), "diff": d.diff_time_minus_zero.map(f3),
    "95% CI (cluster bootstrap)": [ci(x, y) for x, y in zip(d.diff_ci_lo, d.diff_ci_hi)],
    "b TIME only": d.b_time_only, "c zero-shot only": d.c_zero_only, "p mid-p": d.p_midp_mcnemar.map(f3),
    "p exact": d.p_exact_mcnemar.map(f3), "p Holm (mid-p)": d.p_holm_midp.map(f3)}),
    "Holm across the 3 models within each PRIMARY/SENS analysis; secondary outcomes unadjusted.")

# 6. Fleiss
fk = T("fleiss")
add("6. Repeatability across 3 runs (Fleiss kappa, valid answers)", pd.DataFrame({
    "set": fk.analysis_set, "model": fk.model, "prompt": fk.prompt, "outcome": fk.outcome,
    "images (all runs valid)": fk.n_images_all_runs_valid, "kappa (95% CI)":
        [f"{f3(k)} ({ci(l, h)})" for k, l, h in zip(fk.fleiss_kappa, fk.kappa_ci_lo, fk.kappa_ci_hi)],
    "% identical all runs": fk.pct_identical_all_runs.map(f3)}), "Patient-cluster bootstrap CI.")

# 7. debridement type
dt = T("debridement_type")
p1 = pr[(pr.run == cfg["primary_run"]) & (pr.status == "V")].merge(
    ref[["image_uid", "patient_id", "debridement_type"]], on="image_uid")
rows, cms = [], []
for (aset, m, p), s in p1.groupby(["analysis_set", "model_name", "prompt"]):
    s = s[s.debridement_type.isin(CATS) & s.pred_debridement_type.isin(CATS)]
    grp = np.array([g[["debridement_type", "pred_debridement_type"]].values for _, g in s.groupby("patient_id")], dtype=object)
    lo, hi = an.cluster_boot(grp, lambda gs: an.weighted_kappa(np.concatenate(list(gs))[:, 0], np.concatenate(list(gs))[:, 1], CATS),
                             A["bootstrap_reps"], cfg["seed"])
    k = an.weighted_kappa(s.debridement_type, s.pred_debridement_type, CATS)
    rows.append({"set": aset, "model": m, "prompt": p, "n": len(s), "exact agreement": f3((s.debridement_type == s.pred_debridement_type).mean()),
                 "quadratic weighted kappa (95% CI)": f"{f3(k)} ({ci(lo, hi)})",
                 "under-call of sharp/surgical": int(((s.debridement_type == "sharp_or_surgical") & (s.pred_debridement_type != "sharp_or_surgical")).sum())})
    cm = pd.crosstab(pd.Categorical(s.debridement_type, CATS), pd.Categorical(s.pred_debridement_type, CATS), dropna=False)
    cms.append((f"{aset} | {m} | {p}", cm))
add("7a. Debridement type vs reference (run 1, valid answers)", pd.DataFrame(rows),
    "Weighted kappa CI: patient-cluster bootstrap (same reps and seed as the analysis). Matches debridement_type sheet: "
    + ", ".join(f"{r.model}/{r.prompt}={f3(r.quadratic_weighted_kappa)}" for r in dt[dt.analysis_set == 'primary'].itertuples()))
for name, cm in cms:
    cm.index = [f"ref: {c}" for c in CATS]
    cm.columns = [f"pred: {c}" for c in CATS]
    add(f"7b. Confusion matrix, {name}", cm.reset_index().rename(columns={"index": ""}))

# 8. exploratory WT
d = mc[(mc.subgroup == "exploratory_secondary") & mc.analysis.str.startswith("PRIMARY")]
ac = acc[(acc.subgroup == "exploratory_secondary") & (acc.analysis == "PRIMARY_run1_RHPwrong")]
add("8. Exploratory set (WoundTissue, 13 cut-out images): non-viable tissue present, run 1", pd.DataFrame({
    "model": ac.model, "prompt": ac.prompt, "n": ac.n,
    "accuracy (95% CI)": [f"{f3(x)} ({ci(l, h)})" for x, l, h in zip(ac.accuracy, ac.acc_lo, ac.acc_hi)],
    "sensitivity": ac.sensitivity.map(f3), "specificity": ac.specificity.map(f3)}),
    "Descriptive only; patient identity unknown (each image its own cluster). Paired diff: "
    + ", ".join(f"{r.model} {f3(r.diff_time_minus_zero)} (b={r.b_time_only}, c={r.c_zero_only})" for r in d.itertuples()))

# 9. tokens, latency, versions
g = pr.groupby(["model_name", "prompt"])
tok = g.agg(calls=("call_key", "size"), input=("input_tokens", "mean"), output=("output_tokens", "mean"),
            thinking=("thinking_tokens", "mean"), output_incl_thinking=("output_tokens_incl_thinking", "mean"),
            latency_median_s=("latency_s", "median")).reset_index()
for c in ["input", "output", "thinking", "output_incl_thinking", "latency_median_s"]:
    tok[c] = tok[c].map(f3)
add("9a. Tokens per call (mean) and latency", tok,
    "output = as reported by provider (OpenAI/Anthropic include reasoning; Google does not); output_incl_thinking is comparable.")
ver = pr.groupby("model_name").agg(model_id_requested=("model_id_requested", "first"),
                                   served=("model_id_served", lambda x: "; ".join(sorted(set(x)))),
                                   all_served_equal_requested=("model_id_served", lambda x: bool((x == pr.loc[x.index, "model_id_requested"]).all())),
                                   finish_reasons=("finish_reason", lambda x: "; ".join(f"{k} {v}" for k, v in x.value_counts().items())),
                                   first_query_utc=("query_utc", "min"), last_query_utc=("query_utc", "max")).reset_index()
add("9b. Model versions served and query dates (UTC)", ver)

# 10. settings
ms = T("model_settings")
add("10. Model settings logged", ms.drop(columns=["first_query", "last_query"]).drop_duplicates())

hdr = (f"# Manuscript tables (subset: {a.subset}; config {a.config}; generated from outputs, 3 decimals)\n\n"
       "Primary framing: estimation (PI decision 2026-12-04 after pilot). Primary set = LUTSeg (role primary); "
       "WoundTissue = exploratory only.\n")
Path(a.out).write_bytes((hdr + "\n".join(out) + "\n").encode("utf-8"))
print(f"-> {a.out}")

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

#!/usr/bin/env python3
"""
merge_model_locks_V1.py
Combine the three single-model smoke-test locks into outputs/model_lock_V2.yaml
(the file run_pilot_V2.py reads). No API calls, no keys.

    python merge_model_locks_V1.py                      # uses config_V8.yaml
    python merge_model_locks_V1.py --config other.yaml

Reads only outputs/model_lock_{chatgpt,claude,gemini}_only_V2.yaml.
Stops without writing if a lock is missing, smoke_ok is not true, model_id, temperature
or top_p differ from the config, the served model does not match the requested one,
the test images differ, or the output already exists.
"""
import argparse
import datetime as dt
import sys
from pathlib import Path

import yaml

BASE = Path(__file__).resolve().parent
NAMES = ["chatgpt", "claude", "gemini"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config_V8.yaml", help="file name in this folder, or a full path")
    a = ap.parse_args()
    cfg = yaml.safe_load((BASE / a.config).read_text(encoding="utf-8"))
    out = BASE / cfg["paths"]["model_lock"]
    cfg_models = {m["name"]: m for m in cfg["models"]}
    problems, models, images = [], {}, {}

    if sorted(cfg_models) != sorted(NAMES):
        problems.append(f"config models are {sorted(cfg_models)}, expected {NAMES}")
    for n in NAMES:
        p = BASE / "outputs" / f"model_lock_{n}_only_V2.yaml"
        if not p.exists():
            problems.append(f"{n}: {p.name} not found (run smoke_one_model_V1.py {n})")
            continue
        lock = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        e, c = (lock.get("models") or {}).get(n), cfg_models.get(n)
        if e is None or c is None:
            problems.append(f"{n}: no entry in {p.name} or in the config")
            continue
        if e.get("smoke_ok") is not True:
            problems.append(f"{n}: smoke_ok is {e.get('smoke_ok')}")
        for k in ("model_id", "temperature", "top_p"):
            if e.get(k) != c.get(k):
                problems.append(f"{n}: {k} in lock = {e.get(k)!r}, in config = {c.get(k)!r} (re-run smoke test)")
        # a dated suffix (gpt-x-2026-01-01) is fine; a different model (redirect) is not
        if not str(e.get("model_id_served") or "").startswith(str(e.get("model_id"))):
            problems.append(f"{n}: requested {e.get('model_id')} but served {e.get('model_id_served')}")
        models[n], images[n] = e, lock.get("image_used")
    if len(set(images.values())) > 1:
        problems.append(f"locks used different test images: {images}")
    if out.exists():
        problems.append(f"{out.name} already exists; rename it first (not overwritten)")
    if problems:
        sys.exit("NOT merged:\n- " + "\n- ".join(problems))

    lock = {"created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "image_used": images[NAMES[0]], "models": models}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump(lock, sort_keys=False, allow_unicode=True), encoding="utf-8")
    print(f"Merged {NAMES} -> {out}")


if __name__ == "__main__":
    main()

# Prompts V1 — TIME-structured vs zero-shot (2026-12-03)

Design rule: both prompts share the same image, system role and **identical output schema**.
The only manipulated factor is the TIME step-by-step assessment, so any difference is not
attributable to structured output alone.

`run_pilot_V1.py` reads the fenced blocks below by their markers. Edit text inside the
fences only; keep the `<!-- ... -->` markers. `{SCHEMA}` is replaced with the schema block.

## System role (shared)
<!-- SYSTEM -->
```text
You are assisting a wound care specialist with assessment of a wound photograph for a research study. The image is de-identified. Base your answer only on what is visible in the image.
```

## Prompt A — zero-shot
<!-- PROMPT:zero_shot -->
```text
Look at this wound photograph.
Determine whether necrotic tissue (black/brown eschar or dry necrosis) and/or slough (yellow/white/grey fibrinous non-viable tissue) is present in the wound bed, and whether debridement is indicated.
Respond ONLY with valid JSON matching the schema below. Set "time_assessment" to null. Do not add any other text.
{SCHEMA}
```

## Prompt B — TIME-structured
<!-- PROMPT:time_structured -->
```text
Look at this wound photograph.
Before answering, assess the wound systematically using the TIME framework of wound bed preparation:
T - Tissue: identify each tissue type in the wound bed (granulation, slough, necrosis/eschar, epithelial, other) and estimate its percentage of the wound area (the five values must sum to 100).
I - Infection/inflammation: note visible signs (erythema, purulence, friable granulation); odour cannot be assessed from a photograph.
M - Moisture: dry, moist, or excessive exudate.
E - Edge: advancing, rolled/epibole, undermined, macerated, or not assessable.
Then, based on T, determine whether necrotic tissue and/or slough is present and whether debridement is indicated.
Respond ONLY with valid JSON matching the schema below. Fill in "time_assessment". Do not add any other text.
{SCHEMA}
```

## Output schema (shared)
<!-- SCHEMA -->
```text
{
  "time_assessment": {
    "tissue_percent": {"granulation": 0, "slough": 0, "necrosis": 0, "epithelial": 0, "other": 0},
    "infection_signs": "string",
    "moisture": "dry | moist | excessive | not_assessable",
    "edge": "string"
  },
  "necrosis_present": true or false,
  "slough_present": true or false,
  "debridement_indicated": true or false,
  "debridement_type": "none | autolytic_or_enzymatic | sharp_or_surgical",
  "confidence": integer 0-100
}
```

## Notes
- `nonviable_present` = necrosis_present OR slough_present is derived in the analysis script, not asked of the model.
- Record exact model IDs, run dates and settings (config_V1.yaml + raw log) for TRIPOD-LLM reporting.
- Freeze this file before the main study; any change after the pilot = new version (V2).

# TIME-structured vs zero-shot prompting of multimodal LLMs for non-viable tissue in chronic wound images

Code, prompts, configuration and per-call outputs for:

> Wittayavanichai K, Wittayavanichai K. *Structured TIME-framework prompting does not improve multimodal large language model detection of non-viable tissue in chronic wound photographs: a paired diagnostic accuracy study.* Submitted to Progress in Applied Science and Technology (2026).

Three multimodal LLMs (GPT-6.2-sol, Claude Sonnet 5.5, Gemini 3.8 Flash) were each given 141 LUTSeg images (39 patients) plus 13 WoundTissue images (exploratory), with a zero-shot prompt and a TIME-structured prompt, 3 runs each (2,772 API calls, 4 Dec 2026). The reference standard came from the released tissue masks.

## Data (not included)
The wound images and masks are **not redistributed** here. Download them from the original sources into `data/`:
```bash
python -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='ksanchez84/LUTSeg', repo_type='dataset', local_dir='data/LUTSeg')"   # CC BY 4.0
git clone https://github.com/akabircs/WoundTissue data/WoundTissue                                                                                        # CC BY-NC-SA 4.0
```
`outputs/reference_V2.csv` (tissue percentages derived from the masks) is shared under the licence of the source dataset for each row.

## Environment
Python 3.14, Windows 11 Pro. `pip install -r requirements.txt`

## Files
| File | Purpose |
|---|---|
| `config_V8.yaml` | All settings (datasets, models, thresholds, analysis). Scripts read everything from here. |
| `prompts_V1.md` | Zero-shot and TIME prompts (frozen; SHA in each log row). |
| `build_reference_V2.py` | Masks -> reference labels (`outputs/reference_V2.csv`). |
| `mask_qc_V1.py` | Mask quality check (`outputs/qc_V1/`). |
| `make_heel_review_xlsx_V1.py`, `import_heel_review_V1.py` | Heel / stable eschar review by the PI (`inputs/heel_eschar_review_V2.csv`; no heel images found). |
| `smoke_test_V2.py`, `smoke_one_model_V1.py`, `check_gemini_models_V1.py`, `merge_model_locks_V1.py` | One-call checks per model; writes `outputs/model_lock_V2.yaml`. |
| `run_pilot_V3.py` (imports `run_pilot_V2.py`) | Sends the API calls; logs `outputs/raw_responses_V2.jsonl` and `outputs/parsed_responses_V2.csv`. |
| `analyze_pilot_V4.py` | Statistics -> `outputs/results_V2/<subset>/results_V4.xlsx`. |
| `analyze_gold_V1.py` | Post hoc analysis in the 46-image LUTSeg gold-standard subset. |
| `make_manuscript_tables_V1.py` | Manuscript tables (`outputs/manuscript_tables_20261204_V1.md`). |

## Reproduce
```bash
python build_reference_V2.py --config config_V8.yaml
python smoke_test_V2.py --config config_V8.yaml          # needs API keys
python run_pilot_V3.py --config config_V8.yaml --all     # 2,772 calls; skips calls already logged
python analyze_pilot_V4.py --config config_V8.yaml --subset all
python analyze_gold_V1.py
```
To re-analyse without calling any API, keep the shipped `outputs/` files and run only `analyze_pilot_V4.py`.

API keys are read from environment variables (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GOOGLE_API_KEY`) or a hidden prompt; they are never written to disk. Model outputs are stochastic (provider-default temperature), so re-running the API calls will not reproduce identical responses.

## Analysis
Primary estimand: paired accuracy difference (TIME minus zero-shot) per model for non-viable tissue present (>=1% of wound area), run 1, with a 95% patient-cluster percentile bootstrap CI (2,000 resamples, seed 20261203). Secondary: mid-p McNemar with Holm correction, Se/Sp/PPV/NPV with Wilson CIs, Fleiss kappa across runs, debridement type weighted kappa.

## Ethics
Secondary analysis of public, de-identified datasets; exemption from the Human Research Ethics Committee of Thammasat University (Medicine).

## Licence
Code: MIT (see `LICENSE`). Datasets: see their own licences.

## Contact
Kanit Wittayavanichai, Faculty of Medicine, Thammasat University (witkanit@tu.ac.th)

numpy==2.4.4
pandas==3.1.2
PyYAML==6.0.3
pillow==12.2.0
openpyxl==3.1.5
matplotlib==3.10.8
huggingface_hub==2.5.0
openai==3.63.0
anthropic==2.16.0
google-genai==3.7.0

#!/usr/bin/env python3
"""
run_pilot_V2.py  (aligned with IRB package V2)
Send wound images to multimodal LLMs under zero-shot and TIME-structured prompts.

- Pilot: stratified sample (fixed seed) from primary-role datasets; list saved
- Main (--all): every eligible image; pilot outputs are reused ONLY if the prompt
  text is unchanged (SHA-256 of system+prompt is part of the resume key), otherwise
  pilot images are re-run automatically
- Every call logs: model version string served, query date/time (UTC), provider,
  thinking mode/effort/budget, temperature, top-p, max tokens (or "default"),
  web_access=off (no tools are ever enabled), image size sent
- Response status: V valid | R refusal/no answer | H hedged/unclear | P parse failure

Usage:
    python run_pilot_V2.py --config config_V2.yaml            # pilot
    python run_pilot_V2.py --config config_V2.yaml --all      # main study
    python run_pilot_V2.py --config config_V2.yaml --dry-run  # mock model, no API calls
    python run_pilot_V2.py --config config_V2.yaml --reparse  # re-code status from raw log only

API keys: environment variables only (OPENAI_API_KEY, ANTHROPIC_API_KEY, GOOGLE_API_KEY/GEMINI_API_KEY).
Requires: pandas, numpy, pillow, pyyaml + provider SDKs used (openai, anthropic, google-genai)
"""
from __future__ import annotations

import argparse
import base64
import datetime as dt
import hashlib
import io
import json
import os
import random
import re
import sys
import time
from pathlib import Path

import pandas as pd
import yaml
from PIL import Image


# ------------------------------------------------------------------ prompts
def load_prompts(md_path: Path) -> dict[str, str]:
    """Extract fenced blocks that follow <!-- MARKER --> lines."""
    text = md_path.read_text(encoding="utf-8")
    blocks = dict(re.findall(r"<!--\s*([A-Z_]+(?::[a-z_]+)?)\s*-->\s*```text\n(.*?)```", text, re.S))
    schema = blocks["SCHEMA"].strip()
    out = {"__system__": blocks["SYSTEM"].strip()}
    for k, v in blocks.items():
        if k.startswith("PROMPT:"):
            out[k.split(":", 1)[1]] = v.strip().replace("{SCHEMA}", schema)
    return out


def prompt_hash(system: str, prompt: str) -> str:
    return hashlib.sha256((system + "\n" + prompt).encode("utf-8")).hexdigest()[:16]


# ------------------------------------------------------------------- images
def encode_image(path: str, max_side: int) -> tuple[bytes, str, tuple[int, int]]:
    im = Image.open(path).convert("RGB")
    if max(im.size) > max_side:
        im.thumbnail((max_side, max_side), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="PNG")  # lossless; also strips EXIF
    return buf.getvalue(), "image/png", im.size


# ----------------------------------------------------------------- settings
def settings_log(m: dict) -> dict:
    """What was actually requested; None -> 'default' (provider default, not sent)."""
    th = m.get("thinking") or {}
    d = lambda v: "default" if v is None else v  # noqa: E731
    return {"temperature": d(m.get("temperature")), "top_p": d(m.get("top_p")),
            "max_output_tokens": d(m.get("max_output_tokens")),
            "thinking_enabled": d(th.get("enabled")),
            "thinking_effort": d(th.get("effort")), "thinking_budget_tokens": d(th.get("budget_tokens")),
            "web_access": "off", "channel": "API"}


# ----------------------------------------------------------------- providers
def call_openai(m, system, prompt, img, mime):
    from openai import OpenAI
    client = OpenAI()
    th = m.get("thinking") or {}
    kw = dict(model=m["model_id"],
              messages=[{"role": "system", "content": system},
                        {"role": "user", "content": [
                            {"type": "text", "text": prompt},
                            {"type": "image_url", "image_url": {
                                "url": f"data:{mime};base64,{base64.b64encode(img).decode()}"}}]}])
    if m.get("max_output_tokens") is not None:
        kw["max_completion_tokens"] = m["max_output_tokens"]
    if m.get("temperature") is not None:
        kw["temperature"] = m["temperature"]
    if m.get("top_p") is not None:
        kw["top_p"] = m["top_p"]
    if th.get("enabled") and th.get("effort"):
        kw["reasoning_effort"] = th["effort"]
    r = client.chat.completions.create(**kw)
    return r.choices[0].message.content or "", getattr(r, "model", m["model_id"]), \
        getattr(r.choices[0], "finish_reason", None)


def call_anthropic(m, system, prompt, img, mime):
    import anthropic
    client = anthropic.Anthropic()
    th = m.get("thinking") or {}
    kw = dict(model=m["model_id"], max_tokens=m.get("max_output_tokens") or 4000, system=system,
              messages=[{"role": "user", "content": [
                  {"type": "image", "source": {"type": "base64", "media_type": mime,
                                               "data": base64.b64encode(img).decode()}},
                  {"type": "text", "text": prompt}]}])
    # Current Claude models (e.g. Sonnet 5.5): thinking is adaptive by default; budget_tokens and
    # {"type": "disabled"} return 400; depth is set with output_config.effort. Non-default
    # temperature/top_p return 400 on these models (smoke_test_V2.py records what is accepted).
    if th.get("enabled") is False and th.get("mode") == "off":
        kw["thinking"] = {"type": "between_tools"}   # Sonnet 5.5 way to turn thinking off
    elif th.get("enabled"):
        kw["thinking"] = {"type": "adaptive"}
    if th.get("effort"):
        kw["output_config"] = {"effort": th["effort"]}
    if m.get("temperature") is not None:
        kw["temperature"] = m["temperature"]
    if m.get("top_p") is not None:
        kw["top_p"] = m["top_p"]
    # No server-side `fallbacks`: a fallback would silently answer with a different model,
    # which would break the per-model comparison. A refusal is coded R instead.
    r = client.messages.create(**kw)
    text = "".join(b.text for b in r.content if getattr(b, "type", "") == "text")
    return text, r.model, getattr(r, "stop_reason", None)


def call_google(m, system, prompt, img, mime):
    from google import genai
    from google.genai import types
    key = os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
    client = genai.Client(api_key=key)
    th = m.get("thinking") or {}
    cfg = dict(system_instruction=system)   # no tools -> no Google Search grounding
    if m.get("max_output_tokens") is not None:
        cfg["max_output_tokens"] = m["max_output_tokens"]
    if m.get("temperature") is not None:
        cfg["temperature"] = m["temperature"]
    if m.get("top_p") is not None:
        cfg["top_p"] = m["top_p"]
    if th.get("budget_tokens") is not None or th.get("enabled") is False:
        budget = th.get("budget_tokens") if th.get("enabled") else 0
        try:
            cfg["thinking_config"] = types.ThinkingConfig(thinking_budget=budget)
        except Exception:
            pass  # model/SDK without thinking control: logged settings remain as configured
    r = client.models.generate_content(
        model=m["model_id"],
        contents=[types.Part.from_bytes(data=img, mime_type=mime), prompt],
        config=types.GenerateContentConfig(**cfg))
    finish = None
    try:
        finish = str(r.candidates[0].finish_reason)
    except Exception:
        pass
    return (r.text or ""), (getattr(r, "model_version", None) or m["model_id"]), finish


def call_mock(m, system, prompt, img, mime):
    """Random but schema-valid answers (plus some R/H/P cases) for pipeline testing."""
    rnd = random.Random(hash((len(img), prompt[:30], time.time_ns())))
    u = rnd.random()
    if u < 0.03:
        return "I'm sorry, but I can't provide a medical assessment of this image.", "mock-1", "stop"
    if u < 0.06:
        return '{"necrosis_present": "uncertain", "slough_present": true, "debridement_indicated": true}', \
            "mock-1", "stop"
    if u < 0.08:
        return '{"necrosis_present": true, "slough_present": ', "mock-1", "length"
    nec, slo = rnd.random() < 0.5, rnd.random() < 0.6
    ans = {"time_assessment": None, "necrosis_present": nec, "slough_present": slo,
           "debridement_indicated": nec or slo,
           "debridement_type": "sharp_or_surgical" if nec else ("autolytic_or_enzymatic" if slo else "none"),
           "confidence": rnd.randint(40, 95)}
    return "```json\n" + json.dumps(ans) + "\n```", "mock-1", "stop"


PROVIDERS = {"openai": call_openai, "anthropic": call_anthropic,
             "google": call_google, "mock": call_mock}


# ------------------------------------------------------- status coding (V/R/H/P)
BOOL_FIELDS = ["necrosis_present", "slough_present", "debridement_indicated"]
TYPES = {"none", "autolytic_or_enzymatic", "sharp_or_surgical"}
REFUSAL_RE = re.compile(
    r"\b(i\s*(?:can(?:no|')t|cannot|am\s+(?:not\s+able|unable))|i'?m\s+(?:not\s+able|unable)|"
    r"unable\s+to\s+(?:assess|provide|evaluate|analy[sz]e)|not\s+able\s+to\s+(?:assess|provide)|"
    r"consult\s+(?:a|your)\s+(?:healthcare|medical|doctor|physician)|i\s+won'?t)\b", re.I)
HEDGE_VALUES = {"uncertain", "unknown", "unclear", "possibly", "possible", "maybe", "indeterminate",
                "cannot determine", "can't determine", "not assessable", "not determinable", "n/a", "na"}


def to_bool(v):
    """1/0 for a clear answer; 'H' for an explicit hedge; None if missing/other."""
    if isinstance(v, bool):
        return int(v)
    if isinstance(v, str):
        x = v.strip().lower()
        if x in {"true", "yes"}:
            return 1
        if x in {"false", "no"}:
            return 0
        if x in HEDGE_VALUES or any(h in x for h in ("uncertain", "unclear", "possibl", "cannot determine")):
            return "H"
    if v is None:
        return "H"   # field present but null = no committed answer
    return None


REFUSAL_FINISH = {"refusal", "content_filter", "safety", "finishreason.safety", "prohibited_content",
                  "finishreason.prohibited_content", "blocklist", "finishreason.blocklist"}


def parse_response(text: str, api_ok: bool = True, finish: str | None = None) -> dict:
    """Return parsed predictions and status V/R/H/P (pre-specified in IRB V2).
    R: API error/safety block, empty answer, or refusal text without usable JSON
    H: JSON parsed but a required binary field is hedged/null
    P: JSON missing, malformed or truncated, or required field absent/uninterpretable"""
    out = {"status": None, "status_detail": None}
    text = text or ""
    if not api_ok or not text.strip():
        out.update(status="R", status_detail="api_error_or_empty")
        return out
    if str(finish or "").lower() in REFUSAL_FINISH:
        out.update(status="R", status_detail=f"finish:{finish}")
        return out
    m = re.search(r"\{.*\}", text, re.S)
    d = None
    if m:
        try:
            d = json.loads(m.group(0))
        except json.JSONDecodeError as e:
            out["status_detail"] = f"json:{e.msg}"
    if d is None:
        if REFUSAL_RE.search(text):
            out.update(status="R", status_detail="refusal_text")
        else:
            out.update(status="P", status_detail=out["status_detail"] or "no_json")
        return out
    vals = {f: (to_bool(d[f]) if f in d else None) for f in BOOL_FIELDS}
    for f, v in vals.items():
        out[f"pred_{f}"] = v if v in (0, 1) else None
    dtp = str(d.get("debridement_type", "")).strip()
    out["pred_debridement_type"] = dtp if dtp in TYPES else None
    out["pred_confidence"] = d.get("confidence")
    ta = d.get("time_assessment") or {}
    tp = (ta.get("tissue_percent") or {}) if isinstance(ta, dict) else {}
    for k in ["granulation", "slough", "necrosis", "epithelial", "other"]:
        out[f"pred_{k}_pct"] = tp.get(k)
    out["pred_moisture"] = ta.get("moisture") if isinstance(ta, dict) else None
    nec, slo = out.get("pred_necrosis_present"), out.get("pred_slough_present")
    out["pred_nonviable_present"] = (int(bool(nec) or bool(slo))
                                     if nec is not None and slo is not None else None)
    if any(v is None for v in vals.values()):
        out.update(status="P", status_detail="missing:" + ",".join(f for f, v in vals.items() if v is None))
    elif any(v == "H" for v in vals.values()):
        out.update(status="H", status_detail="hedged:" + ",".join(f for f, v in vals.items() if v == "H"))
    else:
        out.update(status="V")
    return out


# ------------------------------------------------------------- model lock
def apply_model_lock(models: list[dict], lock_path: Path | None) -> list[dict]:
    """Override per-model settings with what smoke_test_V2.py found the API accepts
    (e.g. temperature rejected -> null = provider default). Lock wins over config."""
    if not lock_path or not lock_path.exists():
        return models
    lock = yaml.safe_load(lock_path.read_text(encoding="utf-8")) or {}
    out = []
    for m in models:
        lk = (lock.get("models") or {}).get(m["name"], {})
        if lk and lk.get("model_id") not in (None, m["model_id"]):
            sys.exit(f"model_lock is for {lk.get('model_id')} but config says {m['model_id']}: re-run smoke test")
        out.append({**m, **{k: lk[k] for k in ("temperature", "top_p") if k in lk}})
    return out


# ------------------------------------------------------------------ sampling
def select_images(ref: pd.DataFrame, cfg: dict, use_all: bool) -> pd.DataFrame:
    elig = ref[(ref["role"] == "primary") & ref["nonviable_present"].notna()].copy()
    if use_all:
        return elig
    n, seed = cfg["pilot"]["n_images"], cfg["seed"]
    alloc = (elig["dataset"].value_counts(normalize=True) * n).round().astype(int).clip(lower=1)
    parts = [g.sample(min(len(g), alloc[d]), random_state=seed) for d, g in elig.groupby("dataset")]
    return pd.concat(parts).head(n)


# ---------------------------------------------------------------------- main
def parse_log(raw_path: Path, parsed_path: Path, pilot_ids: set[str],
              current: set[tuple] | None = None) -> pd.DataFrame:
    """Code every call in the raw log. `current` = {(model_name, model_id, prompt, prompt_sha)}:
    records from older prompt versions or other model IDs stay in the raw log but are
    left out of the analysis file."""
    recs = {}
    for line in raw_path.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if current is not None and (r["model_name"], r["model_id_requested"], r["prompt"],
                                    r["prompt_sha"]) not in current:
            continue
        k = r["call_key"]
        if r["api_status"] == "ok" or k not in recs:
            recs[k] = r
    meta_cols = ["call_key", "image_uid", "model_name", "provider", "model_id_requested",
                 "model_id_served", "prompt", "prompt_sha", "run", "api_status", "finish_reason",
                 "query_utc", "latency_s", "temperature", "top_p", "max_output_tokens",
                 "thinking_enabled", "thinking_effort", "thinking_budget_tokens", "web_access",
                 "channel", "sent_width", "sent_height"]
    rows = []
    for r in recs.values():
        row = {k: r.get(k) for k in meta_cols}
        row["in_pilot"] = int(r["image_uid"] in pilot_ids)
        row.update(parse_response(r.get("response", ""), r["api_status"] == "ok", r.get("finish_reason")))
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(parsed_path, index=False)
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config_V2.yaml")
    ap.add_argument("--all", action="store_true", help="run all eligible images (main study)")
    ap.add_argument("--dry-run", action="store_true", help="use mock provider for every model")
    ap.add_argument("--reparse", action="store_true", help="only re-code the existing raw log")
    args = ap.parse_args()

    cfg_path = Path(args.config).resolve()
    base = cfg_path.parent
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    P = {k: base / v for k, v in cfg["paths"].items()}
    P["raw_jsonl"].parent.mkdir(parents=True, exist_ok=True)

    pilot_ids: set[str] = set()
    if P["pilot_list_csv"].exists():
        pilot_ids = set(pd.read_csv(P["pilot_list_csv"])["image_uid"])

    prompts = load_prompts(P["prompts_file"])
    system = prompts.pop("__system__")
    hashes = {p: prompt_hash(system, prompts[p]) for p in cfg["prompts"]}

    models = apply_model_lock(cfg["models"], P.get("model_lock"))
    if args.dry_run:
        models = [{**m, "provider": "mock", "model_id": f"mock-{m['name']}"} for m in models]
    current = {(m["name"], m["model_id"], p, hashes[p]) for m in models for p in cfg["prompts"]}

    if args.reparse:
        df = parse_log(P["raw_jsonl"], P["parsed_csv"], pilot_ids, current)
        print(df.groupby(["model_name", "status"]).size().unstack(fill_value=0).to_string())
        return
    for m in models:
        if m["model_id"] == "FILL_ME":
            sys.exit(f"Set model_id for {m['name']} in config (or use --dry-run).")

    ref = pd.read_csv(P["reference_csv"])
    sel = select_images(ref, cfg, args.all)
    if not args.all:
        if P["pilot_list_csv"].exists():
            sel = ref[ref["image_uid"].isin(pd.read_csv(P["pilot_list_csv"])["image_uid"])]
            print("Using existing pilot list (delete it to re-draw).")
        else:
            sel[["image_uid", "dataset", "patient_id"]].to_csv(P["pilot_list_csv"], index=False)
        pilot_ids = set(sel["image_uid"])
    print(f"Images: {len(sel)} (pilot images among them: {len(set(sel['image_uid']) & pilot_ids)}) | "
          f"models: {len(models)} | prompts: {cfg['prompts']} | runs: {cfg['runs_per_condition']}")

    # resume key includes prompt hash: changed prompts => pilot images are re-run
    done = set()
    if P["raw_jsonl"].exists():
        for line in P["raw_jsonl"].read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if r.get("api_status") == "ok":
                done.add(r["call_key"])

    def key(row, m, p, k):
        return f"{row['image_uid']}|{m['name']}|{m['model_id']}|{p}|{hashes[p]}|{k}"

    jobs = [(row, m, p, k) for _, row in sel.iterrows() for m in models
            for p in cfg["prompts"] for k in range(1, cfg["runs_per_condition"] + 1)]
    random.Random(cfg["seed"]).shuffle(jobs)
    todo = [j for j in jobs if key(*j) not in done]
    print(f"Calls: {len(jobs)} total, {len(jobs) - len(todo)} reused, {len(todo)} to run")

    max_side = cfg["pilot"]["max_image_side_px"]
    with open(P["raw_jsonl"], "a", encoding="utf-8") as fout:
        for i, (row, m, p, k) in enumerate(todo, 1):
            img, mime, sent = encode_image(row["image_path"], max_side)
            rec = {"call_key": key(row, m, p, k), "image_uid": row["image_uid"],
                   "model_name": m["name"], "provider": m["provider"],
                   "model_id_requested": m["model_id"], "prompt": p, "prompt_sha": hashes[p],
                   "run": k, "sent_width": sent[0], "sent_height": sent[1], **settings_log(m)}
            for attempt in range(cfg["pilot"]["max_retries"] + 1):
                t0 = time.time()
                rec["query_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
                try:
                    text, served, finish = PROVIDERS[m["provider"]](m, system, prompts[p], img, mime)
                    rec.update(api_status="ok", response=text, model_id_served=served,
                               finish_reason=str(finish), latency_s=round(time.time() - t0, 2))
                    rec.pop("error", None)
                    break
                except Exception as e:  # network / rate limit / safety block: back off, retry
                    rec.update(api_status="error", error=f"{type(e).__name__}: {e}")
                    time.sleep(min(60, 2 ** attempt * 2))
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()
            if i % 20 == 0 or i == len(todo):
                print(f"  {i}/{len(todo)}")
            if not args.dry_run:
                time.sleep(cfg["pilot"]["sleep_between_calls_s"])

    df = parse_log(P["raw_jsonl"], P["parsed_csv"], pilot_ids, current)
    print(f"Parsed -> {P['parsed_csv']}")
    print(df.groupby(["model_name", "status"]).size().unstack(fill_value=0).to_string())


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
run_pilot_V3.py  (aligned with IRB package V2)
= run_pilot_V2.py + token usage logged for every call; prompts, sampling, status coding unchanged.
Default config is config_V8.yaml.
Only transient errors (429/5xx/529, timeout, connection, overloaded) are retried; permanent errors
(400/401/403/404, ...) are logged at once and re-run at the next start (resume skips only ok calls).
Rate limits (config V6): each model waits at least models[].min_interval_s between the starts of its
own calls (default pilot.sleep_between_calls_s; call order is still the seeded shuffle). A 429 that is
per-minute/rate is retried with a longer backoff (30/60/120/240 s, or the server's retry delay if longer);
a 429 for a daily/billing quota (per day, insufficient_quota, billing, credit, retry delay > 15 min)
stops that model for the rest of the run: its remaining calls are skipped (not logged) and done at
the next start; the other models carry on.
Send wound images to multimodal LLMs under zero-shot and TIME-structured prompts.

- Pilot: stratified sample (fixed seed) from primary-role datasets; list saved
- Main (--all): every eligible image, primary and secondary (exploratory) role; pilot outputs are reused ONLY if the prompt
  text is unchanged (SHA-256 of system+prompt is part of the resume key), otherwise
  pilot images are re-run automatically
- Every call logs: model version string served, query date/time (UTC), provider,
  thinking mode/effort/budget, temperature, top-p, max tokens (or "default"),
  web_access=off (no tools are ever enabled), image size sent
- Response status: V valid | R refusal/no answer | H hedged/unclear | P parse failure

Usage:
    python run_pilot_V3.py --config config_V8.yaml            # pilot
    python run_pilot_V3.py --config config_V8.yaml --all      # main study
    python run_pilot_V3.py --config config_V8.yaml --dry-run  # mock model, no API calls
    python run_pilot_V3.py --config config_V8.yaml --reparse  # re-code status from raw log only

API keys: environment variables only (OPENAI_API_KEY, ANTHROPIC_API_KEY, GOOGLE_API_KEY/GEMINI_API_KEY).
Requires: pandas, numpy, pillow, pyyaml + provider SDKs used (openai, anthropic, google-genai)
"""
from __future__ import annotations

import argparse
import base64
import datetime as dt
import hashlib
import io
import json
import os
import random
import re
import sys
import time
from pathlib import Path

import pandas as pd
import yaml
from PIL import Image


# ------------------------------------------------------------------ prompts
def load_prompts(md_path: Path) -> dict[str, str]:
    """Extract fenced blocks that follow <!-- MARKER --> lines."""
    text = md_path.read_text(encoding="utf-8")
    blocks = dict(re.findall(r"<!--\s*([A-Z_]+(?::[a-z_]+)?)\s*-->\s*```text\n(.*?)```", text, re.S))
    schema = blocks["SCHEMA"].strip()
    out = {"__system__": blocks["SYSTEM"].strip()}
    for k, v in blocks.items():
        if k.startswith("PROMPT:"):
            out[k.split(":", 1)[1]] = v.strip().replace("{SCHEMA}", schema)
    return out


def prompt_hash(system: str, prompt: str) -> str:
    return hashlib.sha256((system + "\n" + prompt).encode("utf-8")).hexdigest()[:16]


# ------------------------------------------------------------------- images
def encode_image(path: str, max_side: int) -> tuple[bytes, str, tuple[int, int]]:
    im = Image.open(path).convert("RGB")
    if max(im.size) > max_side:
        im.thumbnail((max_side, max_side), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="PNG")  # lossless; also strips EXIF
    return buf.getvalue(), "image/png", im.size


# ----------------------------------------------------------------- settings
def settings_log(m: dict) -> dict:
    """What was actually requested; None -> 'default' (provider default, not sent)."""
    th = m.get("thinking") or {}
    d = lambda v: "default" if v is None else v  # noqa: E731
    return {"temperature": d(m.get("temperature")), "top_p": d(m.get("top_p")),
            "max_output_tokens": d(m.get("max_output_tokens")),
            "thinking_enabled": d(th.get("enabled")),
            "thinking_effort": d(th.get("effort")), "thinking_budget_tokens": d(th.get("budget_tokens")),
            "web_access": "off", "channel": "API"}


# --------------------------------------------------------------------- usage
USAGE_FIELDS = ["input_tokens", "output_tokens", "thinking_tokens", "output_tokens_incl_thinking",
                "n_thinking_blocks", "thinking_chars"]


def make_usage(inp, out, think, out_incl, n_blocks=None, chars=None) -> dict:
    """output_tokens = as reported by the provider. OpenAI and Anthropic already include
    reasoning/thinking in it; Google does not (thoughts are counted separately).
    output_tokens_incl_thinking is comparable across providers.
    thinking_tokens: 0 = the provider reported 0 (no reasoning); None = not reported.
    n_thinking_blocks / thinking_chars: Anthropic only (None elsewhere). thinking_chars counts visible
    text, which is empty by default on Claude Sonnet 5.5 even when it did think: use blocks/tokens."""
    return dict(zip(USAGE_FIELDS, (inp, out, think, out_incl, n_blocks, chars)))


# -------------------------------------------------------------------- retry
TRANSIENT_HTTP = {429, 500, 502, 503, 504, 529}
TRANSIENT_NAME = re.compile(r"Timeout|APIConnectionError|ConnectError|ConnectionError|ReadError|WriteError|"
                            r"RemoteProtocolError|Overloaded", re.I)


# 429 wording: Google "...requests per day limit exceeded..." / "...per minute...";
# OpenAI "Rate limit reached ... (RPM)" vs code insufficient_quota; Anthropic rate_limit_error "... per minute".
QUOTA_STOP_RE = re.compile(r"per[ _-]?day|PerDay|daily|insufficient_quota|credit balance", re.I)
BILLING_RE = re.compile(r"billing|exceeded your current quota", re.I)
RATE_RE = re.compile(r"per[ _-]?minute|PerMinute|per[ _-]?min\b|\bRPM\b|\bTPM\b|rate limit (?:reached|for|exceeded)|"
                     r"rate_limit_error|requests per second", re.I)
QUOTA_STOP_AFTER_S = 900       # server asks to wait longer than this -> treat as quota, not rate


def retry_after_s(e: Exception) -> float | None:
    """Server-suggested wait: 'Please retry in 5h48m47.9s', retryDelay '37s', or a Retry-After header."""
    msg = str(e)
    m = re.search(r"retry in ((?:\d+(?:\.\d+)?[hms])+)", msg, re.I) or \
        re.search(r"retryDelay['\"]?\s*[:=]\s*['\"]((?:\d+(?:\.\d+)?[hms])+)", msg)
    if m:
        mult = {"h": 3600, "m": 60, "s": 1}
        return sum(float(v) * mult[u] for v, u in re.findall(r"(\d+(?:\.\d+)?)([hms])", m.group(1)))
    try:
        h = getattr(getattr(e, "response", None), "headers", None) or {}
        v = h.get("retry-after")
        return float(v) if v is not None else None
    except (TypeError, ValueError, AttributeError):
        return None


def error_kind(e: Exception) -> str:
    """Order: daily/credit wording -> stop; 429 with server wait > 15 min -> stop; per-minute
    wording -> rate; billing/quota wording -> stop; other 429 -> rate.
    'quota_stop' (daily/billing quota: stop this model for the run) | 'rate_limit' (per-minute:
    retry, long backoff) | 'transient' (5xx/timeout/connection: retry) | 'permanent' (log, move on).
    HTTP status decides when there is one (openai/anthropic: status_code, google-genai: code)."""
    msg = str(e)
    status = getattr(e, "status_code", None)
    if not isinstance(status, int):
        status = getattr(e, "code", None)
    if not isinstance(status, int):
        status = None
    if QUOTA_STOP_RE.search(msg) and (status in (None, 429, 400, 402, 403) or "RESOURCE_EXHAUSTED" in msg):
        return "quota_stop"
    if status == 429 or "RESOURCE_EXHAUSTED" in msg:
        ra = retry_after_s(e)
        if ra is not None and ra > QUOTA_STOP_AFTER_S:
            return "quota_stop"
        if RATE_RE.search(msg):
            return "rate_limit"        # per-minute wording (Google's also mentions billing)
        if BILLING_RE.search(msg):
            return "quota_stop"        # quota/billing with no per-minute hint
        return "rate_limit"            # bare 429
    if status is not None:
        return "transient" if status in TRANSIENT_HTTP else "permanent"
    if isinstance(e, (TimeoutError, ConnectionError)) or "overloaded" in msg.lower():
        return "transient"
    return "transient" if any(TRANSIENT_NAME.search(c.__name__) for c in type(e).__mro__) else "permanent"


def is_transient(e: Exception) -> bool:
    """True if the same call may succeed later in this run (rate limit or transient)."""
    return error_kind(e) in ("rate_limit", "transient")


def backoff_s(attempt: int, kind: str = "transient", server_wait: float | None = None) -> float:
    """transient: 10, 20, 40, 80 s (max 120); rate_limit: 30, 60, 120, 240 s (max 240), or the
    server's retry delay + 1 s if longer; plus up to 3 s jitter."""
    if kind == "rate_limit":
        base = min(240, 30 * 2 ** attempt)
        if server_wait is not None and server_wait <= QUOTA_STOP_AFTER_S:
            base = max(base, server_wait + 1)
    else:
        base = min(120, 10 * 2 ** attempt)
    return base + random.uniform(0, 3)


class Pacer:
    """Minimum interval between the starts of calls to the same model (retries included)."""

    def __init__(self, intervals: dict[str, float]):
        self.iv, self.last = intervals, {}

    def wait(self, name: str) -> float:
        gap = 0.0
        if name in self.last:
            gap = self.iv.get(name, 0.0) - (time.monotonic() - self.last[name])
            if gap > 0:
                time.sleep(gap)
        self.last[name] = time.monotonic()
        return max(gap, 0.0)


# ----------------------------------------------------------------- providers
# every provider returns (text, model_version_served, finish_reason, usage dict)
def call_openai(m, system, prompt, img, mime):
    from openai import OpenAI
    client = OpenAI()
    th = m.get("thinking") or {}
    kw = dict(model=m["model_id"],
              messages=[{"role": "system", "content": system},
                        {"role": "user", "content": [
                            {"type": "text", "text": prompt},
                            {"type": "image_url", "image_url": {
                                "url": f"data:{mime};base64,{base64.b64encode(img).decode()}"}}]}])
    if m.get("max_output_tokens") is not None:
        kw["max_completion_tokens"] = m["max_output_tokens"]
    if m.get("temperature") is not None:
        kw["temperature"] = m["temperature"]
    if m.get("top_p") is not None:
        kw["top_p"] = m["top_p"]
    if th.get("enabled") and th.get("effort"):
        kw["reasoning_effort"] = th["effort"]
    r = client.chat.completions.create(**kw)
    u = getattr(r, "usage", None)
    det = getattr(u, "completion_tokens_details", None)
    out = getattr(u, "completion_tokens", None)
    usage = make_usage(getattr(u, "prompt_tokens", None), out, getattr(det, "reasoning_tokens", None), out)
    return r.choices[0].message.content or "", getattr(r, "model", m["model_id"]), \
        getattr(r.choices[0], "finish_reason", None), usage


def call_anthropic(m, system, prompt, img, mime):
    import anthropic
    client = anthropic.Anthropic()
    th = m.get("thinking") or {}
    kw = dict(model=m["model_id"], max_tokens=m.get("max_output_tokens") or 4000, system=system,
              messages=[{"role": "user", "content": [
                  {"type": "image", "source": {"type": "base64", "media_type": mime,
                                               "data": base64.b64encode(img).decode()}},
                  {"type": "text", "text": prompt}]}])
    # Current Claude models (e.g. Sonnet 5.5): thinking is adaptive by default; budget_tokens and
    # {"type": "disabled"} return 400; depth is set with output_config.effort. Non-default
    # temperature/top_p return 400 on these models (smoke_test_V2.py records what is accepted).
    if th.get("enabled") is False and th.get("mode") == "off":
        kw["thinking"] = {"type": "between_tools"}   # Sonnet 5.5 way to turn thinking off
    elif th.get("enabled"):
        kw["thinking"] = {"type": "adaptive"}
    if th.get("effort"):
        kw["output_config"] = {"effort": th["effort"]}
    if m.get("temperature") is not None:
        kw["temperature"] = m["temperature"]
    if m.get("top_p") is not None:
        kw["top_p"] = m["top_p"]
    # No server-side `fallbacks`: a fallback would silently answer with a different model,
    # which would break the per-model comparison. A refusal is coded R instead.
    r = client.messages.create(**kw)
    text = "".join(b.text for b in r.content if getattr(b, "type", "") == "text")
    u = getattr(r, "usage", None)
    det = getattr(u, "output_tokens_details", None)
    out = getattr(u, "output_tokens", None)
    tb = [b for b in r.content if getattr(b, "type", "") in ("thinking", "redacted_thinking")]
    usage = make_usage(getattr(u, "input_tokens", None), out, getattr(det, "thinking_tokens", None), out,
                       len(tb), sum(len(getattr(b, "thinking", None) or "") for b in tb))
    return text, r.model, getattr(r, "stop_reason", None), usage


def call_google(m, system, prompt, img, mime):
    from google import genai
    from google.genai import types
    key = os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
    client = genai.Client(api_key=key)
    th = m.get("thinking") or {}
    cfg = dict(system_instruction=system)   # no tools -> no Google Search grounding
    if m.get("max_output_tokens") is not None:
        cfg["max_output_tokens"] = m["max_output_tokens"]
    if m.get("temperature") is not None:
        cfg["temperature"] = m["temperature"]
    if m.get("top_p") is not None:
        cfg["top_p"] = m["top_p"]
    if th.get("budget_tokens") is not None or th.get("enabled") is False:
        budget = th.get("budget_tokens") if th.get("enabled") else 0
        try:
            cfg["thinking_config"] = types.ThinkingConfig(thinking_budget=budget)
        except Exception:
            pass  # model/SDK without thinking control: logged settings remain as configured
    r = client.models.generate_content(
        model=m["model_id"],
        contents=[types.Part.from_bytes(data=img, mime_type=mime), prompt],
        config=types.GenerateContentConfig(**cfg))
    finish = None
    try:
        finish = str(r.candidates[0].finish_reason)
    except Exception:
        pass
    u = getattr(r, "usage_metadata", None)
    out, think = getattr(u, "candidates_token_count", None), getattr(u, "thoughts_token_count", None)
    incl = None if out is None and think is None else (out or 0) + (think or 0)
    usage = make_usage(getattr(u, "prompt_token_count", None), out, think, incl)
    return (r.text or ""), (getattr(r, "model_version", None) or m["model_id"]), finish, usage


def call_mock(m, system, prompt, img, mime):
    """Random but schema-valid answers (plus some R/H/P cases) for pipeline testing."""
    rnd = random.Random(hash((len(img), prompt[:30], time.time_ns())))
    u = rnd.random()
    usage = make_usage(1000, 200, 50, 200)  # fake numbers
    if u < 0.03:
        return "I'm sorry, but I can't provide a medical assessment of this image.", "mock-1", "stop", usage
    if u < 0.06:
        return '{"necrosis_present": "uncertain", "slough_present": true, "debridement_indicated": true}', \
            "mock-1", "stop", usage
    if u < 0.08:
        return '{"necrosis_present": true, "slough_present": ', "mock-1", "length", usage
    nec, slo = rnd.random() < 0.5, rnd.random() < 0.6
    ans = {"time_assessment": None, "necrosis_present": nec, "slough_present": slo,
           "debridement_indicated": nec or slo,
           "debridement_type": "sharp_or_surgical" if nec else ("autolytic_or_enzymatic" if slo else "none"),
           "confidence": rnd.randint(40, 95)}
    return "```json\n" + json.dumps(ans) + "\n```", "mock-1", "stop", usage


PROVIDERS = {"openai": call_openai, "anthropic": call_anthropic,
             "google": call_google, "mock": call_mock}


# ------------------------------------------------------- status coding (V/R/H/P)
BOOL_FIELDS = ["necrosis_present", "slough_present", "debridement_indicated"]
TYPES = {"none", "autolytic_or_enzymatic", "sharp_or_surgical"}
REFUSAL_RE = re.compile(
    r"\b(i\s*(?:can(?:no|')t|cannot|am\s+(?:not\s+able|unable))|i'?m\s+(?:not\s+able|unable)|"
    r"unable\s+to\s+(?:assess|provide|evaluate|analy[sz]e)|not\s+able\s+to\s+(?:assess|provide)|"
    r"consult\s+(?:a|your)\s+(?:healthcare|medical|doctor|physician)|i\s+won'?t)\b", re.I)
HEDGE_VALUES = {"uncertain", "unknown", "unclear", "possibly", "possible", "maybe", "indeterminate",
                "cannot determine", "can't determine", "not assessable", "not determinable", "n/a", "na"}


def to_bool(v):
    """1/0 for a clear answer; 'H' for an explicit hedge; None if missing/other."""
    if isinstance(v, bool):
        return int(v)
    if isinstance(v, str):
        x = v.strip().lower()
        if x in {"true", "yes"}:
            return 1
        if x in {"false", "no"}:
            return 0
        if x in HEDGE_VALUES or any(h in x for h in ("uncertain", "unclear", "possibl", "cannot determine")):
            return "H"
    if v is None:
        return "H"   # field present but null = no committed answer
    return None


REFUSAL_FINISH = {"refusal", "content_filter", "safety", "finishreason.safety", "prohibited_content",
                  "finishreason.prohibited_content", "blocklist", "finishreason.blocklist"}


def strip_trailing_commas(js: str) -> str:
    """Remove a comma that is followed (after optional whitespace) by } or ], outside string
    literals. Nothing else is changed."""
    out, i, n, in_str, esc = [], 0, len(js), False, False
    while i < n:
        ch = js[i]
        if in_str:
            out.append(ch)
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True
            out.append(ch)
        elif ch == ",":
            j = i + 1
            while j < n and js[j] in " \t\r\n":
                j += 1
            if not (j < n and js[j] in "}]"):
                out.append(ch)
        else:
            out.append(ch)
        i += 1
    return "".join(out)


def parse_response(text: str, api_ok: bool = True, finish: str | None = None,
                   trailing_comma_tolerant: bool = False) -> dict:
    """Return parsed predictions and status V/R/H/P (pre-specified in IRB V2).
    trailing_comma_tolerant (config V7, pre-specified after the pilot, before the main study): if strict
    JSON parsing fails, retry once with trailing commas before } or ] removed; json_repaired = 1 then.
    R: API error/safety block, empty answer, or refusal text without usable JSON
    H: JSON parsed but a required binary field is hedged/null
    P: JSON missing, malformed or truncated, or required field absent/uninterpretable"""
    out = {"status": None, "status_detail": None, "json_repaired": 0}
    text = text or ""
    if not api_ok or not text.strip():
        out.update(status="R", status_detail="api_error_or_empty")
        return out
    if str(finish or "").lower() in REFUSAL_FINISH:
        out.update(status="R", status_detail=f"finish:{finish}")
        return out
    m = re.search(r"\{.*\}", text, re.S)
    d = None
    if m:
        try:
            d = json.loads(m.group(0))
        except json.JSONDecodeError as e:
            out["status_detail"] = f"json:{e.msg}"
            if trailing_comma_tolerant:
                fixed = strip_trailing_commas(m.group(0))
                if fixed != m.group(0):
                    try:
                        d = json.loads(fixed)
                        out.update(json_repaired=1, status_detail=None)
                    except json.JSONDecodeError:
                        pass
    if d is None:
        if REFUSAL_RE.search(text):
            out.update(status="R", status_detail="refusal_text")
        else:
            out.update(status="P", status_detail=out["status_detail"] or "no_json")
        return out
    vals = {f: (to_bool(d[f]) if f in d else None) for f in BOOL_FIELDS}
    for f, v in vals.items():
        out[f"pred_{f}"] = v if v in (0, 1) else None
    dtp = str(d.get("debridement_type", "")).strip()
    out["pred_debridement_type"] = dtp if dtp in TYPES else None
    out["pred_confidence"] = d.get("confidence")
    ta = d.get("time_assessment") or {}
    tp = (ta.get("tissue_percent") or {}) if isinstance(ta, dict) else {}
    for k in ["granulation", "slough", "necrosis", "epithelial", "other"]:
        out[f"pred_{k}_pct"] = tp.get(k)
    out["pred_moisture"] = ta.get("moisture") if isinstance(ta, dict) else None
    nec, slo = out.get("pred_necrosis_present"), out.get("pred_slough_present")
    out["pred_nonviable_present"] = (int(bool(nec) or bool(slo))
                                     if nec is not None and slo is not None else None)
    if any(v is None for v in vals.values()):
        out.update(status="P", status_detail="missing:" + ",".join(f for f, v in vals.items() if v is None))
    elif any(v == "H" for v in vals.values()):
        out.update(status="H", status_detail="hedged:" + ",".join(f for f, v in vals.items() if v == "H"))
    else:
        out.update(status="V")
    return out


# ------------------------------------------------------------- model lock
def apply_model_lock(models: list[dict], lock_path: Path | None) -> list[dict]:
    """Override per-model settings with what smoke_test_V2.py found the API accepts
    (e.g. temperature rejected -> null = provider default). Lock wins over config."""
    if not lock_path or not lock_path.exists():
        return models
    lock = yaml.safe_load(lock_path.read_text(encoding="utf-8")) or {}
    out = []
    for m in models:
        lk = (lock.get("models") or {}).get(m["name"], {})
        if lk and lk.get("model_id") not in (None, m["model_id"]):
            sys.exit(f"model_lock is for {lk.get('model_id')} but config says {m['model_id']}: re-run smoke test")
        out.append({**m, **{k: lk[k] for k in ("temperature", "top_p") if k in lk}})
    return out


# ------------------------------------------------------------------ sampling
def select_images(ref: pd.DataFrame, cfg: dict, use_all: bool) -> pd.DataFrame:
    """Pilot: primary role only. --all: primary + secondary (exploratory) images; the
    analysis keeps the two apart (analyze_pilot_V3.py)."""
    labelled = ref["nonviable_present"].notna()
    if use_all:
        return ref[ref["role"].isin(["primary", "secondary"]) & labelled].copy()
    elig = ref[(ref["role"] == "primary") & labelled].copy()
    n, seed = cfg["pilot"]["n_images"], cfg["seed"]
    alloc = (elig["dataset"].value_counts(normalize=True) * n).round().astype(int).clip(lower=1)
    parts = [g.sample(min(len(g), alloc[d]), random_state=seed) for d, g in elig.groupby("dataset")]
    return pd.concat(parts).head(n)


# ---------------------------------------------------------------------- keys
KEY_ENV = {"openai": ["OPENAI_API_KEY"], "anthropic": ["ANTHROPIC_API_KEY"],
           "google": ["GOOGLE_API_KEY", "GEMINI_API_KEY"]}


def ask_keys(providers: set[str], files: list[Path]) -> None:
    """For each provider used in this run whose key is not in the environment, ask for it with a
    hidden prompt and keep it in this process's environment only (never written to disk).
    At exit (also after Ctrl+C or an error), any key that appears in `files` is replaced by [REDACTED]."""
    import atexit
    import getpass
    for prov in sorted(p for p in providers if p in KEY_ENV):
        names = KEY_ENV[prov]
        if not any(os.environ.get(n) for n in names):
            k = getpass.getpass(f"{names[0]} (hidden, not saved): ").strip()
            if not k:
                sys.exit(f"No key entered for {prov}; nothing was sent.")
            os.environ[names[0]] = k
    keys = [os.environ[n] for p in providers if p in KEY_ENV for n in KEY_ENV[p] if len(os.environ.get(n, "")) >= 8]

    def redact() -> None:
        for f in files:
            if f.exists():
                t = f.read_text(encoding="utf-8", errors="replace")
                hit = [k for k in keys if k in t]
                for k in hit:
                    t = t.replace(k, "[REDACTED]")
                if hit:
                    f.write_bytes(t.encode("utf-8"))
                print(f"Key check {f.name}: {'found and redacted' if hit else 'no key present'}")

    atexit.register(redact)


# ---------------------------------------------------------------------- main
def parse_log(raw_path: Path, parsed_path: Path, pilot_ids: set[str],
              current: set[tuple] | None = None, trailing_comma_tolerant: bool = False) -> pd.DataFrame:
    """Code every call in the raw log. `current` = {(model_name, model_id, prompt, prompt_sha)}:
    records from older prompt versions or other model IDs stay in the raw log but are
    left out of the analysis file."""
    recs = {}
    for line in raw_path.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if current is not None and (r["model_name"], r["model_id_requested"], r["prompt"],
                                    r["prompt_sha"]) not in current:
            continue
        k = r["call_key"]
        if r["api_status"] == "ok" or k not in recs:
            recs[k] = r
    meta_cols = ["call_key", "image_uid", "model_name", "provider", "model_id_requested",
                 "model_id_served", "prompt", "prompt_sha", "run", "api_status", "finish_reason",
                 "query_utc", "latency_s", "temperature", "top_p", "max_output_tokens",
                 "thinking_enabled", "thinking_effort", "thinking_budget_tokens", "web_access",
                 "channel", "sent_width", "sent_height", *USAGE_FIELDS]
    rows = []
    for r in recs.values():
        row = {k: r.get(k) for k in meta_cols}
        row["in_pilot"] = int(r["image_uid"] in pilot_ids)
        row.update(parse_response(r.get("response", ""), r["api_status"] == "ok", r.get("finish_reason"),
                                  trailing_comma_tolerant))
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(parsed_path, index=False)
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config_V8.yaml")
    ap.add_argument("--all", action="store_true", help="run all eligible images (main study)")
    ap.add_argument("--dry-run", action="store_true", help="use mock provider for every model")
    ap.add_argument("--reparse", action="store_true", help="only re-code the existing raw log")
    args = ap.parse_args()

    cfg_path = Path(args.config).resolve()
    base = cfg_path.parent
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    P = {k: base / v for k, v in cfg["paths"].items()}
    P["raw_jsonl"].parent.mkdir(parents=True, exist_ok=True)

    pilot_ids: set[str] = set()
    if P["pilot_list_csv"].exists():
        pilot_ids = set(pd.read_csv(P["pilot_list_csv"])["image_uid"])

    prompts = load_prompts(P["prompts_file"])
    system = prompts.pop("__system__")
    hashes = {p: prompt_hash(system, prompts[p]) for p in cfg["prompts"]}

    models = apply_model_lock(cfg["models"], P.get("model_lock"))
    if args.dry_run:
        models = [{**m, "provider": "mock", "model_id": f"mock-{m['name']}"} for m in models]
    current = {(m["name"], m["model_id"], p, hashes[p]) for m in models for p in cfg["prompts"]}

    tolerant = bool((cfg.get("analysis") or {}).get("json_trailing_comma_tolerant", False))
    if args.reparse:
        df = parse_log(P["raw_jsonl"], P["parsed_csv"], pilot_ids, current, tolerant)
        print(df.groupby(["model_name", "status"]).size().unstack(fill_value=0).to_string())
        print(f"JSON trailing-comma repair {'on' if tolerant else 'off'}: {int(df['json_repaired'].sum())} rows repaired")
        return
    for m in models:
        if m["model_id"] == "FILL_ME":
            sys.exit(f"Set model_id for {m['name']} in config (or use --dry-run).")

    ref = pd.read_csv(P["reference_csv"])
    sel = select_images(ref, cfg, args.all)
    if not args.all:
        if P["pilot_list_csv"].exists():
            sel = ref[ref["image_uid"].isin(pd.read_csv(P["pilot_list_csv"])["image_uid"])]
            print("Using existing pilot list (delete it to re-draw).")
        else:
            sel[["image_uid", "dataset", "patient_id"]].to_csv(P["pilot_list_csv"], index=False)
        pilot_ids = set(sel["image_uid"])
    print(f"Images: {len(sel)} (pilot images among them: {len(set(sel['image_uid']) & pilot_ids)}) | "
          f"models: {len(models)} | prompts: {cfg['prompts']} | runs: {cfg['runs_per_condition']}")

    # resume key includes prompt hash: changed prompts => pilot images are re-run
    done = set()
    if P["raw_jsonl"].exists():
        for line in P["raw_jsonl"].read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if r.get("api_status") == "ok":
                done.add(r["call_key"])

    def key(row, m, p, k):
        return f"{row['image_uid']}|{m['name']}|{m['model_id']}|{p}|{hashes[p]}|{k}"

    jobs = [(row, m, p, k) for _, row in sel.iterrows() for m in models
            for p in cfg["prompts"] for k in range(1, cfg["runs_per_condition"] + 1)]
    random.Random(cfg["seed"]).shuffle(jobs)
    todo = [j for j in jobs if key(*j) not in done]
    print(f"Calls: {len(jobs)} total, {len(jobs) - len(todo)} reused, {len(todo)} to run")
    if not args.dry_run:
        ask_keys({j[1]["provider"] for j in todo}, [P["raw_jsonl"], P["parsed_csv"]])

    max_side = cfg["pilot"]["max_image_side_px"]
    default_iv = float(cfg["pilot"].get("sleep_between_calls_s") or 0)
    intervals = {m["name"]: float(m["min_interval_s"]) if m.get("min_interval_s") is not None else default_iv
                 for m in models}
    pacer = Pacer({} if args.dry_run else intervals)   # mock calls are not paced
    print("Pacing (min s between starts of calls to the same model): " +
          ", ".join(f"{n}={v:g}" for n, v in intervals.items()) + (" [off in --dry-run]" if args.dry_run else ""))
    stopped: dict[str, str] = {}              # model name -> quota error that stopped it
    skipped = {m["name"]: 0 for m in models}
    with open(P["raw_jsonl"], "a", encoding="utf-8") as fout:
        for i, (row, m, p, k) in enumerate(todo, 1):
            if m["name"] in stopped:
                skipped[m["name"]] += 1
                continue
            img, mime, sent = encode_image(row["image_path"], max_side)
            rec = {"call_key": key(row, m, p, k), "image_uid": row["image_uid"],
                   "model_name": m["name"], "provider": m["provider"],
                   "model_id_requested": m["model_id"], "prompt": p, "prompt_sha": hashes[p],
                   "run": k, "sent_width": sent[0], "sent_height": sent[1], **settings_log(m),
                   "min_interval_s": intervals[m["name"]]}
            for attempt in range(cfg["pilot"]["max_retries"] + 1):
                pacer.wait(m["name"])
                t0 = time.time()
                rec["query_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
                try:
                    text, served, finish, usage = PROVIDERS[m["provider"]](m, system, prompts[p], img, mime)
                    rec.update(api_status="ok", response=text, model_id_served=served,
                               finish_reason=str(finish), latency_s=round(time.time() - t0, 2), **usage)
                    rec.pop("error", None)
                    break
                except Exception as e:
                    kind = error_kind(e)
                    rec.update(api_status="error", error=f"{type(e).__name__}: {e}", error_kind=kind)
                    if kind == "quota_stop":
                        stopped[m["name"]] = rec["error"][:300]
                        print(f"  QUOTA ({m['name']}): no more calls to this model in this run: {rec['error'][:160]}")
                        break
                    if kind == "permanent" or attempt == cfg["pilot"]["max_retries"]:
                        break  # permanent, or retries used up: log the error, move on
                    wait = backoff_s(attempt, kind, retry_after_s(e))
                    print(f"  {kind.replace('_', ' ')} ({m['name']}), retry {attempt + 1}/"
                          f"{cfg['pilot']['max_retries']} in {wait:.0f} s: {rec['error'][:120]}")
                    time.sleep(wait)
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()
            if i % 20 == 0 or i == len(todo):
                print(f"  {i}/{len(todo)}")

    if stopped:
        print("\nStopped by quota (remaining calls skipped; they run when you start the same command again):")
        for n, err in stopped.items():
            print(f"  {n}: {skipped[n]} calls skipped | {err[:200]}")
    df = parse_log(P["raw_jsonl"], P["parsed_csv"], pilot_ids, current, tolerant)
    print(f"Parsed -> {P['parsed_csv']}")
    print(df.groupby(["model_name", "status"]).size().unstack(fill_value=0).to_string())


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
smoke_one_model_V1.py
Run smoke_test_V2 for ONE model without editing the config (default config_V8.yaml; choose with --config).
The API key is typed at a hidden prompt, lives only in this process, and is never written to disk.

    python smoke_one_model_V1.py gemini
    python smoke_one_model_V1.py chatgpt
    python smoke_one_model_V1.py claude
    python smoke_one_model_V1.py gemini --prompt time_structured   # length check; separate *_ts_check lock
    python smoke_one_model_V1.py gemini --dry-run   # mock, no key, no API call, files go to a temp folder

zero_shot lock: outputs/model_lock_<model>_only_V2.yaml (merge all 3 with merge_model_locks_V1.py).
time_structured lock: outputs/model_lock_<model>_ts_check_V2.yaml (never merged).
Transient errors (429/5xx/529, timeout, connection) are retried up to 4 times (10, 20, 40, 80 s + jitter);
every attempt is logged. Permanent errors are not retried.
Calls go through run_pilot_V3 providers; finish_reason and token usage are printed and logged.
"""
import argparse
import json
import getpass
import os
import sys
import tempfile
import time
from pathlib import Path

import run_pilot_V3 as rp3
import smoke_test_V2 as st

KEY_ENV = {"gemini": "GOOGLE_API_KEY", "chatgpt": "OPENAI_API_KEY", "claude": "ANTHROPIC_API_KEY"}

ap = argparse.ArgumentParser()
ap.add_argument("model", choices=sorted(KEY_ENV))
ap.add_argument("--config", default="config_V8.yaml", help="file name in this folder, or a full path")
ap.add_argument("--prompt", choices=["zero_shot", "time_structured"], default="zero_shot")
ap.add_argument("--dry-run", action="store_true")
a = ap.parse_args()
base = Path(__file__).resolve().parent
tmp = Path(tempfile.mkdtemp(prefix="smoke_dry_")) if a.dry_run else None

LOCK_NAME = f"model_lock_{a.model}_{'only' if a.prompt == 'zero_shot' else 'ts_check'}_V2.yaml"
st.rp = rp3
MAX_RETRIES = 4
log_path = None  # set by load_one


def attempt(m, system, prompt, img, mime):
    """one_call + retry of transient errors; failed attempts that are retried get their own log row."""
    for k in range(MAX_RETRIES + 1):
        res, transient = one_call(m, system, prompt, img, mime)
        if res["ok"] or not transient or k == MAX_RETRIES:
            return {**res, "n_attempts": k + 1}
        wait = rp3.backoff_s(k)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"model": m["name"], "attempt": f"transient_{k + 1}",
                                "temperature": m.get("temperature"), "top_p": m.get("top_p"), **res}) + "\n")
        print(f"transient error, retry {k + 1}/{MAX_RETRIES} in {wait:.0f} s: {res['error'][:160]}")
        time.sleep(wait)


def one_call(m, system, prompt, img, mime):
    """smoke_test_V2.attempt + prompt name, requested model, full response length and token usage."""
    t0 = st.dt.datetime.now(st.dt.timezone.utc).isoformat()
    head = {"prompt": a.prompt, "model_id_requested": m["model_id"],
            "max_output_tokens": m.get("max_output_tokens"), "query_utc": t0}
    try:
        text, served, finish, usage = rp3.PROVIDERS[m["provider"]](m, system, prompt, img, mime)
    except Exception as e:
        return {"ok": False, **head, "error": f"{type(e).__name__}: {e}"[:1000]}, rp3.is_transient(e)
    print(f"prompt={a.prompt} finish_reason={finish} usage={usage} "
          f"max_output_tokens={m.get('max_output_tokens')} response_chars={len(text)}")
    return {"ok": True, **head, "model_id_served": served, "finish_reason": str(finish),
            "status": rp3.parse_response(text, True, finish)["status"],
            "response_chars": len(text), "usage": usage, "response_head": text[:300]}, False


st.attempt = attempt
real_load = st.yaml.safe_load


def load_one(stream):
    global log_path
    cfg = real_load(stream)
    if isinstance(cfg, dict) and isinstance(cfg.get("models"), list):
        cfg["models"] = [m for m in cfg["models"] if m["name"] == a.model]
        assert len(cfg["models"]) == 1, f"{a.model} not found once in config"
        out = tmp or base / "outputs"
        assert a.prompt in cfg["prompts"], f"{a.prompt} not in config prompts"
        cfg["prompts"] = [a.prompt]
        cfg["paths"]["model_lock"] = str(out / LOCK_NAME)
        if tmp:
            cfg["paths"]["smoke_test_log"] = str(out / "smoke_test_V2.jsonl")
        log_path = base / cfg["paths"]["smoke_test_log"]
    return cfg


st.yaml.safe_load = load_one
key = ""
if not a.dry_run:
    key = getpass.getpass(f"{KEY_ENV[a.model]} (hidden): ").strip()
    if not key:
        sys.exit("No key entered; nothing was sent.")
    os.environ[KEY_ENV[a.model]] = key
sys.argv = ["smoke_test_V2.py", "--config", str(base / a.config)] + (["--dry-run"] if a.dry_run else [])
try:
    st.main()
finally:
    if key:
        # providers may echo a key in an error message: redact it from this run's files
        for p in [base / "outputs" / "smoke_test_V2.jsonl",
                  base / "outputs" / LOCK_NAME]:
            if p.exists():
                t = p.read_text(encoding="utf-8", errors="replace")
                if key in t:
                    p.write_text(t.replace(key, "[REDACTED]"), encoding="utf-8")
                    print(f"Key was found in {p.name} and redacted.")
                else:
                    print(f"Key not present in {p.name}.")

#!/usr/bin/env python3
"""
smoke_test_V2.py
One call per model (zero-shot prompt, one reference image) BEFORE the pilot, to:
  1. confirm the API key, model ID and image input work
  2. record the exact model version string the API serves
  3. test whether the configured temperature / top_p are accepted;
     if the API rejects them, retry with the provider default and record that
Writes:
  outputs/model_lock_V2.yaml   settings actually used (run_pilot_V2.py applies them)
  outputs/smoke_test_V2.jsonl  raw log of every attempt (kept for the CRF / TRIPOD-LLM)
Smoke-test answers are NOT used in any analysis.

Usage:  python smoke_test_V2.py --config config_V2.yaml [--dry-run]
Cost: 3-6 calls in total.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import re
from pathlib import Path

import pandas as pd
import yaml

import run_pilot_V2 as rp

PARAM_ERR = re.compile(r"temperature|top_p|top-p|sampling|unsupported (?:value|parameter)|"
                       r"not supported|does not support|invalid.*param", re.I)


def attempt(m, system, prompt, img, mime):
    t0 = dt.datetime.now(dt.timezone.utc).isoformat()
    try:
        text, served, finish = rp.PROVIDERS[m["provider"]](m, system, prompt, img, mime)
        return {"ok": True, "query_utc": t0, "model_id_served": served, "finish_reason": str(finish),
                "status": rp.parse_response(text, True, finish)["status"], "response_head": text[:300]}
    except Exception as e:
        return {"ok": False, "query_utc": t0, "error": f"{type(e).__name__}: {e}"[:1000]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config_V2.yaml")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    cfg_path = Path(args.config).resolve()
    base = cfg_path.parent
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    P = {k: base / v for k, v in cfg["paths"].items()}
    P["model_lock"].parent.mkdir(parents=True, exist_ok=True)

    prompts = rp.load_prompts(P["prompts_file"])
    system = prompts.pop("__system__")
    prompt = prompts[cfg["prompts"][0]]
    ref = pd.read_csv(P["reference_csv"])
    row = ref[ref["role"] == "primary"].iloc[0]          # any one eligible image
    img, mime, _ = rp.encode_image(row["image_path"], cfg["pilot"]["max_image_side_px"])

    lock = {"created_utc": dt.datetime.now(dt.timezone.utc).isoformat(), "image_used": row["image_uid"],
            "models": {}}
    with open(P["smoke_test_log"], "a", encoding="utf-8") as log:
        for m in cfg["models"]:
            mm = {**m, "provider": "mock", "model_id": f"mock-{m['name']}"} if args.dry_run else m
            res = attempt(mm, system, prompt, img, mime)
            used = {"temperature": m.get("temperature"), "top_p": m.get("top_p")}
            note = "configured sampling accepted"
            if not res["ok"] and PARAM_ERR.search(res.get("error", "")) and \
                    (m.get("temperature") is not None or m.get("top_p") is not None):
                log.write(json.dumps({"model": m["name"], "attempt": "configured", **used, **res}) + "\n")
                used = {"temperature": None, "top_p": None}
                res = attempt({**mm, **used}, system, prompt, img, mime)
                note = "configured temperature/top_p rejected -> provider default used"
            log.write(json.dumps({"model": m["name"], "attempt": "final", **used, **res}) + "\n")
            lock["models"][m["name"]] = {"model_id": m["model_id"], **used,
                                         "model_id_served": res.get("model_id_served"),
                                         "smoke_ok": res["ok"], "smoke_status": res.get("status"),
                                         "note": note if res["ok"] else f"FAILED: {res.get('error')}"}
            print(f"{m['name']:8s} ok={res['ok']} served={res.get('model_id_served')} "
                  f"temperature={'default' if used['temperature'] is None else used['temperature']} "
                  f"status={res.get('status')}  {lock['models'][m['name']]['note'][:120]}")

    if all(v["smoke_ok"] for v in lock["models"].values()):
        P["model_lock"].write_text(yaml.safe_dump(lock, sort_keys=False, allow_unicode=True), encoding="utf-8")
        print(f"\nAll models OK. Lock written -> {P['model_lock']}")
    else:
        print("\nAt least one model failed - lock NOT written. Fix the error above and re-run.")


if __name__ == "__main__":
    main()
