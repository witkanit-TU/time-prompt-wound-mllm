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
