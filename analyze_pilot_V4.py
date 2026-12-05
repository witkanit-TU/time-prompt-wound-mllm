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
