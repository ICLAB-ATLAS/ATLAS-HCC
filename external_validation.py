"""External validation of the frozen ATLAS imaging marker (one row: TTV + morphology beyond TTV) + clinical variables.

Nothing is refitted on external patients: the morphology weights, standardisation, marker weights and clinical coefficients all come from frozen_model.json
(made by survival_analysis.py --freeze on the INTERNAL cohorts). Each external cohort (e.g. HK, Taichung) is analysed SEPARATELY.

Reported per external cohort:
  * marker HR per 1 SD, alone and adjusted for the frozen clinical variables (the Cox model only estimates the coefficient of the fixed score)
  * C-index of the frozen model (marker + clinical) vs the frozen clinical-only model on the same patients, with a paired bootstrap 95% CI of the difference
  * log-rank test and patient file for high/low risk using the cutoff LOCKED from the internal cohorts (internal median of the marker score)
"""
import argparse, json, os, re, sys, warnings
import numpy as np, pandas as pd
from lifelines import CoxPHFitter
from lifelines.statistics import logrank_test
from lifelines.utils import concordance_index
warnings.filterwarnings("ignore")

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True, help="frozen_model.json from the internal run (survival_analysis.py --freeze)")
ap.add_argument("--features", required=True, help="csv with pid + the 3D feature columns for the external patients (same column names as the internal features file; may also contain a 'cohort' column)")
ap.add_argument("--bio", required=True, help="folder with biomarkers_<COHORT><suffix>.xlsx for each external cohort")
ap.add_argument("--cohorts", default="HK,Taichung", help="comma-separated external cohorts, analysed separately")
ap.add_argument("--suffix", default="")
ap.add_argument("--out", required=True)
ap.add_argument("--colmap", default="", help="optional json file {cohort: {time,event,afp,age,count,sex,alb,plat,inr,hbs,hcv}} naming the Excel columns of each external cohort; missing keys use the OP column names")
ap.add_argument("--boot", type=int, default=1000)
ap.add_argument("--filter", default="", help="optional json {cohort: {column: value}} keeping only matching rows, e.g. {\"HK\": {\"Hospital\": \"QMH\"}}")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
M = json.load(open(a.model))
DEF = dict(time="Overall survival", event="Death", afp="AFP", age="Age", count="Tumor number", sex="Sex", alb="ALB", plat="PLAT", inr="PTINR", hbs="HBsAg", hcv="HCV")
CM = json.load(open(a.colmap)) if a.colmap else {}
nc = lambda d: d.rename(columns=lambda c: re.sub(r"\s+", " ", str(c).replace("\n", " ")).strip())
F = pd.read_csv(a.features, dtype={"pid": str})
mo = M["morphology"]; cols = mo["features"]; w = np.array(mo["weights"]); rs = M["residual_on_ttv_std"]; mc = M["marker_cox"]; CLIN = M["clinical_variables"]
miss = [c for c in cols if c not in F.columns]
if miss: sys.exit(f"The external features file lacks these feature columns used by the frozen model: {miss}")
rows, pats = [], []
for coh in [c.strip() for c in a.cohorts.split(",") if c.strip()]:
    cm = dict(DEF, **CM.get(coh, {}))
    path = os.path.join(a.bio, f"biomarkers_{coh}{a.suffix}.xlsx")
    d = nc(pd.read_excel(path))
    if "pid" not in d.columns:
        for alt in ("pid_y", "pid_x"):
            if alt in d.columns: d["pid"] = d[alt]; break
    for col_, val_ in (json.loads(a.filter).get(coh, {}) if a.filter else {}).items():
        d = d[d[col_].astype(str).str.strip() == str(val_)]
    d["pid"] = d["pid"].astype(str); num = lambda k: pd.to_numeric(d[cm[k]], errors="coerce")
    t = pd.DataFrame({"pid": d["pid"], "cohort": coh, "duration": num("time"), "event": num("event"), "ttv": pd.to_numeric(d["total_tumor_volume_cc"], errors="coerce"),
                      "count": num("count"), "afp_log10": np.log10(num("afp").clip(lower=0) + 1), "age": num("age"), "sex_male": (num("sex") == 1).astype(float).where(num("sex").notna()),
                      "alb": num("alb"), "plat100": num("plat") / 100000.0, "inr_x10": num("inr") * 10.0, "hbsag": num("hbs"), "hcv": num("hcv")})
    t = t.merge(F[["pid"] + cols], on="pid", how="left"); n0 = len(t); t = t[t.duration > 0]
    # imaging side: same transforms and standardisation as the internal data
    nf = int(t[cols].isna().any(axis=1).sum())
    X = np.zeros((len(t), len(cols)))
    for j, c in enumerate(cols):
        st = mo["feature_stats"][c]; v = pd.to_numeric(t[c], errors="coerce")
        if st["log"]: v = np.log10(v.clip(lower=st["minpos"])) if st["pos"] else np.log10(v.clip(lower=0) + 1)
        X[:, j] = ((v - st["mean"]) / st["sd"]).fillna(0.0).values   # a missing feature is set to the internal average (0 after standardising)
    lp = X @ w; morph = (lp - mo["lp_mean"]) / mo["lp_sd"]
    ttv_log10 = np.log10(t.ttv.clip(lower=0) + 1); ttv_std = (ttv_log10 - M["ttv_log10"]["mean"]) / M["ttv_log10"]["sd"]
    ttv_sd = ttv_std if M["ttv_unit"] == "sd" else ttv_log10
    resid = morph - (rs["slope"] * ttv_std.values + rs["intercept"]); orth = (resid - rs["resid_mean"]) / rs["resid_sd"]
    l2 = mc["coef_ttv_sd"] * ttv_sd.values + mc["coef_morph_beyond_ttv"] * orth; t["tm_score"] = (l2 - mc["lp_mean"]) / mc["lp_sd"]
    need = ["duration", "event", "ttv", "tm_score"] + CLIN; ok = t[need].notna().all(axis=1); t = t[ok].reset_index(drop=True)
    print(f"\n=== {coh}: {n0} patients in the file, {len(t)} analysed ({n0 - len(t)} dropped: no follow-up or missing clinical/TTV value); {nf} patients had >= 1 missing 3D feature set to the internal average ===")
    if t.event.sum() < 10: print(f"   WARNING: only {int(t.event.sum())} events, results are unstable")
    # frozen linear predictors (coefficients from the internal model, NOT refitted)
    cf = M["coef_marker_plus_clinical"]; cc = M["coef_clinical_only"]
    t["lp_frozen_full"] = sum(cf[k] * t[k] for k in cf); t["lp_frozen_clin"] = sum(cc[k] * t[k] for k in cc)
    T, E = t.duration.values, t.event.values
    # HR of the fixed marker score (the Cox model only estimates its coefficient)
    m1 = CoxPHFitter().fit(t[["tm_score", "duration", "event"]], "duration", "event"); s1 = m1.summary.loc["tm_score"]
    m2 = CoxPHFitter().fit(t[["tm_score"] + CLIN + ["duration", "event"]], "duration", "event"); s2 = m2.summary.loc["tm_score"]
    c_full = concordance_index(T, -t.lp_frozen_full, E); c_clin = concordance_index(T, -t.lp_frozen_clin, E); c_mk = concordance_index(T, -t.tm_score, E)
    rng = np.random.default_rng(1); dd = []
    for _ in range(a.boot):
        i = rng.integers(0, len(t), len(t))
        if E[i].sum() < 5: continue
        dd.append(concordance_index(T[i], -t.lp_frozen_full.values[i], E[i]) - concordance_index(T[i], -t.lp_frozen_clin.values[i], E[i]))
    lo, hi = np.percentile(dd, [2.5, 97.5])
    hi_grp = t.tm_score > mc["internal_median_score"]; lr = logrank_test(T[hi_grp], T[~hi_grp], E[hi_grp], E[~hi_grp]) if hi_grp.any() and (~hi_grp).any() else None
    t["risk_group_locked_internal_median"] = np.where(hi_grp, "high", "low")
    rows.append(dict(cohort=coh, N=len(t), events=int(E.sum()), marker_HR_per_SD_alone=s1["exp(coef)"], lo_alone=s1["exp(coef) lower 95%"], hi_alone=s1["exp(coef) upper 95%"], p_alone=s1["p"],
                     marker_HR_per_SD_adjusted=s2["exp(coef)"], lo_adj=s2["exp(coef) lower 95%"], hi_adj=s2["exp(coef) upper 95%"], p_adjusted=s2["p"],
                     C_marker_alone=c_mk, C_frozen_marker_plus_clinical=c_full, C_frozen_clinical_only=c_clin, C_difference=c_full - c_clin, C_diff_boot_lo=lo, C_diff_boot_hi=hi,
                     n_high=int(hi_grp.sum()), n_low=int((~hi_grp).sum()), logrank_p_high_vs_low=(lr.p_value if lr else np.nan)))
    r = rows[-1]
    print(f"   marker HR per SD, alone: {r['marker_HR_per_SD_alone']:.2f} ({r['lo_alone']:.2f}-{r['hi_alone']:.2f}), p = {r['p_alone']:.3g}")
    print(f"   marker HR per SD, adjusted for {len(CLIN)} clinical variables: {r['marker_HR_per_SD_adjusted']:.2f} ({r['lo_adj']:.2f}-{r['hi_adj']:.2f}), p = {r['p_adjusted']:.3g}")
    print(f"   C-index, frozen model: marker + clinical {c_full:.3f}, clinical only {c_clin:.3f}, difference {c_full - c_clin:+.3f} (bootstrap 95% CI {lo:+.3f} to {hi:+.3f}); marker alone {c_mk:.3f}")
    print(f"   high vs low risk (internal median cutoff {mc['internal_median_score']:.2f}): {int(hi_grp.sum())} vs {int((~hi_grp).sum())} patients, log-rank p = {r['logrank_p_high_vs_low']:.3g}")
    pats.append(t[["pid", "cohort", "duration", "event", "tm_score", "lp_frozen_full", "risk_group_locked_internal_median"]])
R = pd.DataFrame(rows); R.round(4).to_csv(os.path.join(a.out, "external_validation_results.csv"), index=False)
pd.concat(pats).round(4).to_csv(os.path.join(a.out, "external_patient_scores.csv"), index=False)
print("\nWrote", os.path.join(a.out, "external_validation_results.csv"), "and external_patient_scores.csv")
