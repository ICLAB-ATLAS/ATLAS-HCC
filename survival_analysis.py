#!/usr/bin/env python3
"""survival_analysis.py -- ONE script for everything in the analysis, with a fixed written plan (nothing is tuned after seeing results).

MAIN GOAL: show that 3D image-derived biomarkers (TTV + 3D morphology) are INDEPENDENT predictors of overall survival
after adjusting for standard clinical variables, in the pooled OP + RFA + TACE cohort (no treatment term, as Figure 5).

WHAT THIS SCRIPT DOES
  (Solution 1 = composite score [S2 below]; Solution 2 = stepwise over TTV + standalone morphology score + clinical [S6];
   Solution 3 = LASSO / signature selection [elastic-net, LASSO, in S4].)
  S1  Stepwise variant     : ONE bidirectional stepwise Cox over TTV + ALL of our individual 3D features + the 12 clinical variables.
  S6  Stepwise    : univariate Cox for every candidate (TTV, morphology score, 12 clinical) -> significant ones into ONE stepwise -> final model.
                             A variable removed by the rule is NOT put back in the figure; its value if forced in is reported in the caption and a csv.
  S2  Composite   : ONE combined "3D score": TTV is put INTO THE FEATURE POOL with the morphology features (nothing forced),
                             the score is built by a cross-validated penalised model -> Figure 1 (3D score + clinical variables).
  S3  TTV and morphology as TWO separate markers in one Cox model -> Figure 2. The morphology score is built by exactly the same
                             procedure as the 3D score, just without TTV in the pool.
  S4  Different statistical methods (fixed list, all reported): elastic-net Cox (MAIN), ridge Cox, univariate screen + multivariable Cox,
                             random survival forest (if scikit-survival is installed). Same folds, same pool, same clinical baseline.
  S5  Univariate table: each feature on its own, alone and adjusted for the clinical baseline.

FROZEN RULES (also written to analysis_settings.txt before any result is computed)
  1. Pool = our 21 prespecified features of extract_3d_features.py (none dropped by hand). Size-type features log10-transformed;
     everything standardised across all patients. TTV = standardised log10(TTV cc + 1).
  2. Score building (S2-S4): outcome-blind near-duplicate removal (|r| > 0.90, fixed order, TTV first), then out-of-fold scores from
     repeated stratified 5-fold CV (strata = cohort x event). Clinical variables are never used to build a score.
     Elastic net: l1_ratio 0.5, penalty from inner 3-fold CV on the training part (fixed grid), cohort-stratified Cox, selected when |weight| >= 0.01,
     stable when selected in >= 70% of the fits.
  3. Clinical baseline: bidirectional stepwise (enter: likelihood-ratio p < 0.05; remove: Wald p > 0.05; a removed variable never re-enters)
     among the 12 prespecified clinical variables ALONE, chosen once, used in both figures and every comparison.
  4. MAIN Cox models: pooled, no treatment term. Treatment-adjusted and per-cohort fits are saved separately in extra/.
  5. Main method = elastic net (named before the run). The other methods are sensitivity analyses and are all reported.

  python survival_analysis.py --features <features_3d_pred_all5.csv> --bio <final_biomarker_files> --out <out_dir> --jobs 8
"""
import argparse, os, re, warnings, json
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator
from lifelines import CoxPHFitter
from lifelines.utils import concordance_index
from sklearn.model_selection import StratifiedKFold
from scipy import stats
from joblib import Parallel, delayed
import textwrap
warnings.filterwarnings("ignore")
try:
    from sksurv.ensemble import RandomSurvivalForest
    from sksurv.util import Surv
    HAVE_RSF = True
except Exception:
    HAVE_RSF = False

ap = argparse.ArgumentParser()
ap.add_argument("--features", required=True); ap.add_argument("--bio", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--suffix", default=""); ap.add_argument("--drop", default="status,volume_vs_excel_pct", help="non-feature columns in the features file")
ap.add_argument("--reps", type=int, default=5); ap.add_argument("--folds", type=int, default=5)
ap.add_argument("--main_method", choices=["enet","ridge"], default="enet", help="method that builds the MAIN morphology / 3D score (default elastic net; ridge = no feature selection, all pool features weighted)"); ap.add_argument("--clin_select", choices=["stepwise","univariable"], default="stepwise", help="stepwise = bidirectional stepwise on clinical data alone (default). univariable = each clinical candidate tested alone by Cox; those with p < --p_uni are entered together, no further elimination"); ap.add_argument("--p_uni", type=float, default=0.05); ap.add_argument("--fig5_heldout", action="store_true", help="also compute the HELD-OUT (5-fold x5 cross-validated) C-index of the five Figure 5 models (clinical = AFP, age, BCLC; + size and count; + TBR; + TTV; + TTV, size and count) with bootstrap 95% CIs, saved to fig5_heldout_cindex.csv")
ap.add_argument("--boot", type=int, default=1000)
ap.add_argument("--freeze", action="store_true", help="after the main figures, save the FINAL internal model (feature weights, standardisation, marker weights, clinical Cox coefficients) as frozen_model.json for external validation"); ap.add_argument("--nested_select", action="store_true", help="repeat the univariable clinical screen INSIDE every training fold of the held-out C-index (needs --clin_select univariable); selected variables are re-chosen from the training fold only")
ap.add_argument("--endpoint", choices=["os","rfs","mixed"], default="os", help="os = overall survival (default). rfs = recurrence-free survival (time = Recurrence free survival, event = recurrence or death) for OP and RFA only; TACE has no recurrence data"); ap.add_argument("--cohorts", default="OP,RFA,TACE", help="comma-separated cohorts to analyse, e.g. OP,RFA (use with --endpoint rfs) or TACE"); ap.add_argument("--minimal", action="store_true", help="draw ONLY the 3D-score figures: pooled (Fig_3d_composite_cox) and one per dataset (Fig_3d_composite_cox_OP / _RFA / _TACE); all tables and csv files are still written"); ap.add_argument("--l1", type=float, default=0.5); ap.add_argument("--grid", default="0.003,0.01,0.03,0.1,0.3"); ap.add_argument("--ridge_grid", default="0.01,0.03,0.1,0.3,1.0")
ap.add_argument("--r", type=float, default=0.90); ap.add_argument("--stab", type=float, default=0.70); ap.add_argument("--coef_thr", type=float, default=0.01)
ap.add_argument("--univ_p", type=float, default=0.05, help="univariate screen threshold (method S4-univariate)")
ap.add_argument("--rsf_trees", type=int, default=100)
ap.add_argument("--seed", type=int, default=0); ap.add_argument("--jobs", type=int, default=4)
ap.add_argument("--p_in", type=float, default=0.05); ap.add_argument("--p_out", type=float, default=0.05)
ap.add_argument("--ttv_unit", choices=["log10", "sd"], default="log10", help="unit of the TTV hazard ratio in the Cox models/figures: log10 = per 10-fold increase (default), sd = per 1 SD of log10 TTV. Scores are always per 1 SD")
ap.add_argument("--drop_clin", default="", help="sensitivity analysis: comma-separated clinical variables removed from the candidate list (e.g. bili_log10); patients kept the same")
ap.add_argument("--no_select", action="store_true", help="clinical baseline = ALL remaining prespecified clinical candidates entered together, with NO stepwise selection (use with --drop_clin for a prespecified list such as four prespecified variables)")
ap.add_argument("--extra_features", default="", help="optional csv with pid + new feature columns (e.g. curvature, convexity); they join the same pool and go through the same rules")
ap.add_argument("--log_extra", default="", help="comma-separated names of extra size-type features to log10-transform")
ap.add_argument("--no_impute", action="store_true", help="drop patients with missing feature values instead of using the cohort median")
ap.add_argument("--drop_nofeat", action="store_true", help="drop patients that have no feature row at all (default: cohort median, so N matches the earlier figures)")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True); EX = os.path.join(a.out, "extra"); os.makedirs(EX, exist_ok=True)
GRID = [float(x) for x in a.grid.split(",")]; RGRID = [float(x) for x in a.ridge_grid.split(",")]
METHODS = ["enet"] + (["lasso"] if a.l1 < 1.0 else []) + ["ridge", "univ"] + (["rsf"] if HAVE_RSF else [])
FULLM = ["enet"] + (["lasso"] if a.l1 < 1.0 else []) + ["ridge"]
COMB_ONLY = ["enet_forced"] + [f"full_{m}" for m in FULLM]
MM = a.main_method
NET = "Ridge" if MM == "ridge" else ("LASSO" if a.l1 >= 1.0 else "Elastic-net")
MNAME = {"enet": ("Elastic-net Cox" + (" (main)" if MM == "enet" else " (sensitivity)")), "ridge": "Ridge Cox (no selection)" + (" (main)" if MM == "ridge" else ""), "univ": f"Univariate screen (p<{a.univ_p}) + multivariable Cox",
         "rsf": "Random survival forest", "enet_forced": f"{NET} Cox, TTV forced in (earlier run)", "lasso": "LASSO Cox (l1 ratio 1.0)",
         "full_enet": "Elastic-net Cox, TTV + ALL features (no near-duplicate removal)", "full_lasso": "LASSO Cox, TTV + ALL features (no near-duplicate removal)", "full_ridge": "Ridge Cox, TTV + ALL features (no near-duplicate removal)"}

# ---------------------------------------------------------------- frozen plan
LOGF_OWN = ["volume_cc", "main_volume_cc", "surface_area_mm2", "max_feret_3d_mm", "pca_major_mm", "pca_minor_mm", "radial_mean_mm", "z_extent_mm", "surface_to_volume", "max_centroid_dist_mm", "n_components"]
_skip = {"pid", "cohort", "morph_error"} | set(a.drop.split(","))
FEAT_ALL = [c for c in pd.read_csv(a.features, nrows=0).columns if c not in _skip]
if a.extra_features:
    FEAT_ALL += [c for c in pd.read_csv(a.extra_features, nrows=0).columns if c not in _skip and c not in FEAT_ALL]
    LOGF_OWN += [c for c in a.log_extra.split(",") if c]
with open(os.path.join(a.out, "analysis_settings.txt"), "w") as fh:
    fh.write(json.dumps(dict(vars(a), methods_run=METHODS, rsf_available=HAVE_RSF, feature_order=FEAT_ALL, log10_features=LOGF_OWN,
                             main_cox="pooled, no treatment term", main_method=("Ridge Cox" if MM == "ridge" else f"{NET} Cox (l1_ratio {a.l1})")), indent=2))

COHS = [x.strip() for x in a.cohorts.split(",") if x.strip()]
ENDP = {"rfs": "recurrence-free survival", "mixed": "recurrence-free survival (OP, RFA) or overall survival (TACE)"}.get(a.endpoint, "overall survival"); COHTXT = " + ".join(COHS)
if a.endpoint == "rfs" and "TACE" in COHS: raise SystemExit("RFS needs recurrence data, which TACE does not have: use --cohorts OP,RFA with --endpoint rfs, and run TACE separately with --endpoint os --cohorts TACE")
nc = lambda d: d.rename(columns=lambda c: re.sub(r"\s+", " ", str(c).replace("\n", " ")).strip())
C = {"OP": dict(time="Overall survival", event="Death", afp="AFP", age="Age", bclc="BCLC", count="Tumor number", sex="Sex", alb="ALB", bili="BILI", plat="PLAT", inr="PTINR", hbs="HBsAg", hcv="HCV", size="Tumor size"),
     "RFA": dict(time="Overall survival", event="Death", afp="AFP", age="Age", bclc="BCLC", count="Tumor number", sex="Sex", alb="ALB", bili="BILI", plat="PLAT", inr="PTINR", hbs="HBsAg", hcv="HCV", size="Tumor size"),
     "TACE": dict(time="os", event="death", afp="afp", age="age", bclc="bclc", count="tumor_count_clinical", sex="Sex (0:女,1:男 )", alb="ALB", bili="BILI", plat="PLAT", inr="PTINR", hbs="HBsAg", hcv="HCV", size="tumor_size_clinical")}

# ---------------------------------------------------------------- data
F = pd.read_csv(a.features, dtype={"pid": str})
if "morph_error" in F.columns: F = F[F["morph_error"].isna()].drop(columns=["morph_error"])
if a.extra_features:
    E_ = pd.read_csv(a.extra_features, dtype={"pid": str}); E_ = E_.drop(columns=[c for c in E_.columns if c in F.columns and c != "pid"])
    F = F.merge(E_, on="pid", how="left"); print(f"Extra features merged from {a.extra_features}: {[c for c in E_.columns if c != 'pid']}")
FE = [c for c in FEAT_ALL if c in F.columns]
F[FE] = F[FE].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
const = [c for c in FE if F[c].nunique(dropna=True) <= 1]; FE = [c for c in FE if c not in const]
print(f"Own features found: {len(FEAT_ALL)}; constant (dropped): {const}; usable: {len(FE)}")
fr = []
for n, c in C.items():
    if n not in COHS: continue
    d = nc(pd.read_excel(os.path.join(a.bio, f"biomarkers_{n}{a.suffix}.xlsx"))); d["pid"] = d["pid"].astype(str); num = lambda k: pd.to_numeric(d[k], errors="coerce")
    b = pd.DataFrame({"pid": d["pid"], "cohort": n, "duration": (num("Recurrence free survival") if (a.endpoint == "rfs" or (a.endpoint == "mixed" and n != "TACE")) else num(c["time"])), "event": (((num("Recur") == 1) | (num(c["event"]) == 1)).astype(float) if (a.endpoint == "rfs" or (a.endpoint == "mixed" and n != "TACE")) else num(c["event"])), "ttv": num("total_tumor_volume_cc"), "afp": num(c["afp"]),
                      "age": num(c["age"]), "bclc": num(c["bclc"]), "count": num(c["count"]),
                      "sex_male": (num(c["sex"]) == 1).astype(float).where(num(c["sex"]).notna()), "alb": num(c["alb"]), "bili_log10": np.log10(num(c["bili"]).clip(lower=0.01)),
                      "plat100": num(c["plat"]) / 100000.0, "inr_x10": num(c["inr"]) * 10.0, "hbsag": num(c["hbs"]), "hcv": num(c["hcv"]), "size_cm": num(c["size"])})
    fr.append(b.merge(F[["pid"] + FE], on="pid", how="left"))
df0 = pd.concat(fr, ignore_index=True); n_all = len(df0); df0 = df0[df0.duration > 0]
need = ["duration", "event", "ttv", "afp", "age", "bclc", "count", "sex_male", "alb", "bili_log10", "plat100", "inr_x10", "hbsag", "hcv", "size_cm"]
okrow = df0[need].notna().all(axis=1)
_why = pd.Series("", index=df0.index)
_why[~okrow] = "missing clinical value in: " + df0[need].isna().apply(lambda r: ",".join(r.index[r]), axis=1)
_why[okrow & df0[FE].isna().all(axis=1)] = "no feature row at all (" + ("dropped" if a.drop_nofeat else "cohort median used") + ")"
_why[okrow & df0[FE].isna().any(axis=1) & df0[FE].notna().any(axis=1)] = "some features missing (" + ("dropped" if a.no_impute else "cohort median used") + ")"
_ex = df0.assign(reason=_why)[["pid", "cohort", "reason"]]; _ex = _ex[_ex.reason != ""]
_ex.to_csv(os.path.join(a.out, "excluded_or_imputed_patients.csv"), index=False)
print(f"Patients in the biomarker files: {n_all}; with positive follow-up: {len(df0)}. Not used or imputed, by reason (list in excluded_or_imputed_patients.csv):")
print(_ex.assign(reason=_ex.reason.str.slice(0, 70)).groupby(["reason", "cohort"]).size().to_string() if len(_ex) else "  none")
if a.drop_nofeat: df0 = df0[~(okrow & df0[FE].isna().all(axis=1))]
if not a.no_impute:
    for f in FE: df0[f] = df0[f].fillna(df0.groupby("cohort")[f].transform("median"))
df = df0.dropna().reset_index(drop=True)
df["ttv_log10"] = np.log10(df.ttv.clip(lower=0) + 1); df["afp_log10"] = np.log10(df.afp.clip(lower=0) + 1)
zs = lambda v: (v - v.mean()) / (v.std() if v.std() > 0 else 1)
FSTAT = {}
for n in FE:
    v = df[n].copy(); _lg = n in LOGF_OWN; _pos = bool((v > 0).all()); _mp = float(v[v > 0].min()) if (v > 0).any() else 1.0
    if _lg: v = np.log10(v) if _pos else np.log10(v.clip(lower=0) + 1)
    FSTAT[n] = dict(log=bool(_lg), pos=_pos, minpos=_mp, mean=float(v.mean()), sd=float(v.std() if v.std() > 0 else 1.0)); df[n] = zs(v)
TTVSTAT = dict(mean=float(df.ttv_log10.mean()), sd=float(df.ttv_log10.std()))
df["ttv_std"] = zs(df.ttv_log10); df["ttv_sd"] = df["ttv_std"] if a.ttv_unit == "sd" else df["ttv_log10"]   # ttv_std (standardised) is always what the score-building pool uses
print(f"N = {len(df)}, events = {int(df.event.sum())}  (expected: N = 1,395, events = 856); cohorts: {df.cohort.value_counts().to_dict()}")
for c_ in COHS[1:]: df["coh_" + c_] = (df.cohort == c_).astype(float)
COHV = ["coh_" + c_ for c_ in COHS[1:]]
CLIN = ["count", "bclc", "afp_log10", "age", "sex_male", "alb", "bili_log10", "plat100", "inr_x10", "hbsag", "hcv", "size_cm"]
_dc = [c for c in a.drop_clin.split(",") if c]
if _dc: print(f"SENSITIVITY ANALYSIS: clinical variables removed from the candidate list: {_dc} (same patients as the main run)"); CLIN = [c for c in CLIN if c not in _dc]
TTVL = "Total tumor volume (per SD)" if a.ttv_unit == "sd" else "Total tumor volume\n(per 10-fold increase)"
TTVU = "standardised log10 TTV, per 1 SD" if a.ttv_unit == "sd" else "log10 TTV, hazard ratio per 10-fold increase"
L = {"ttv_sd": TTVL, "morph_sd": "Morphology score (per SD)", "d3_sd": "3D score\n(TTV + morphology, per SD)", "ttv_std": "Total tumor volume (log10)",
     "count": "Tumor number", "bclc": "BCLC stage", "afp_log10": "AFP", "age": "Age", "sex_male": "Male sex", "alb": "Albumin", "bili_log10": "Bilirubin", "plat100": "Platelets",
     "inr_x10": "INR", "hbsag": "HBsAg positive", "hcv": "HCV positive", "size_cm": "Tumor diameter (manual)"}
nice = lambda c: L[c] if c in L else c.replace("_", " ")
flat = lambda s: s.replace("\n", " ")

# ---------------------------------------------------------------- outcome-blind near-duplicate removal (TTV first)
order = ["ttv_std"] + FE; kept, dropped = [], []
for c in order:
    hit = next((k for k in kept if abs(np.corrcoef(df[c], df[k])[0, 1]) > a.r), None)
    (dropped.append((c, hit, np.corrcoef(df[c], df[hit])[0, 1])) if hit else kept.append(c))
POOL = [c for c in kept if c != "ttv_std"]
print(f"\nNear-duplicate rule (|r| > {a.r}, fixed order, survival not used): kept {len(POOL)} of {len(FE)} features")
for c, k, r_ in dropped: print(f"  dropped {nice(c)}  (r = {r_:.2f} with {nice(k)})")
print("  morphology pool:", [nice(c) for c in POOL])

# ---------------------------------------------------------------- check: is the clinical "manual diameter" the same thing as our 3D longest diameter?
print("\nCheck of the clinical manual tumor diameter (size_cm, from the Excel files) against our 3D measurements (Spearman rho, all patients):")
for _c in ("max_feret_3d_mm", "pca_major_mm"):
    if _c in df.columns: print(f"  manual diameter vs {_c}: rho = {stats.spearmanr(df.size_cm, df[_c])[0]:.2f}")
print(f"  manual diameter vs TTV: rho = {stats.spearmanr(df.size_cm, df.ttv)[0]:.2f}")
print("  manual diameter by cohort (median, min, max; check the unit is cm):"); print(df.groupby("cohort").size_cm.agg(["median", "min", "max"]).round(2).to_string())
# ---------------------------------------------------------------- Cox helpers
def fit(v, coh=False): return CoxPHFitter().fit(df[v + (COHV if coh else []) + ["duration", "event"]], "duration", "event")
def stepwise(cands, forced=(), log_title=""):
    inc, never, log = list(forced), set(), []
    for it in range(300):
        changed = False; base_ll = fit(inc).log_likelihood_ if inc else None; best = None
        for c in cands:
            if c in inc or c in never: continue
            try:
                m = fit(inc + [c]); st = (2 * (m.log_likelihood_ - base_ll)) if inc else m.log_likelihood_ratio_test().test_statistic; p = stats.chi2.sf(st, 1)
            except Exception:
                continue
            if p < a.p_in and (best is None or p < best[1]): best = (c, p)
        if best: inc.append(best[0]); log.append(f"  + added   {flat(nice(best[0]))}  (likelihood-ratio p = {best[1]:.2g})"); changed = True
        rem = [c for c in inc if c not in forced]
        if rem:
            try:
                sm = fit(inc).summary.loc[rem, "p"]; w = sm.idxmax()
                if sm[w] > a.p_out: inc.remove(w); never.add(w); log.append(f"  - removed {flat(nice(w))}  (p = {sm[w]:.3f})"); changed = True
            except Exception:
                pass
        if not changed: break
    print(log_title); print("\n".join(log) if log else "  (nothing entered)"); print("  kept:", [flat(nice(x)) for x in inc])
    return inc
def table(v, coh=False):
    m = fit(v, coh); s = m.summary
    return m, pd.DataFrame({"variable": [nice(x) for x in v], "HR": s.loc[v, "exp(coef)"].values, "lo": s.loc[v, "exp(coef) lower 95%"].values, "hi": s.loc[v, "exp(coef) upper 95%"].values, "p": s.loc[v, "p"].values})
strat_lab = lambda t: (t.cohort.astype(str) + "_" + t.event.astype(int).astype(str)).values
def cv_c(v, reps=a.reps):
    cs = []
    for r_ in range(reps):
        pr = np.zeros(len(df))
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=100 + r_).split(df, strat_lab(df)):
            m = CoxPHFitter().fit(df.iloc[tr][v + ["duration", "event"]], "duration", "event"); pr[te] = m.predict_partial_hazard(df.iloc[te][v]).values
        cs.append(concordance_index(df.duration, -pr, df.event))
    return float(np.mean(cs))
def lrt(big, small):
    st = 2 * (fit(big).log_likelihood_ - fit(small).log_likelihood_); d_ = len(big) - len(small); return st, d_, stats.chi2.sf(st, d_)
def cstrat(t, lp):
    num = den = 0.0
    for c_ in t.cohort.unique():
        mk = (t.cohort == c_).values
        if t.event.values[mk].sum() > 0: num += mk.sum() * concordance_index(t.duration.values[mk], -lp[mk], t.event.values[mk]); den += mk.sum()
    return num / den

# ---------------------------------------------------------------- clinical baseline (clinical variables alone)
print("\n=== Clinical baseline: stepwise on the 12 clinical variables alone (rule fixed before any imaging marker is added) ===")
if a.no_select:
    CLIN_A = list(CLIN); print("Clinical baseline: NO selection; all prespecified candidates entered together:", [flat(nice(c)) for c in CLIN_A])
elif a.clin_select == "univariable":
    _uni = []
    for _c in CLIN:
        _s = fit([_c]).summary.loc[_c]; _uni.append(dict(variable=flat(nice(_c)), HR=_s["exp(coef)"], lo=_s["exp(coef) lower 95%"], hi=_s["exp(coef) upper 95%"], p=_s["p"], decision="KEPT" if _s["p"] < a.p_uni else "NOT ADDED"))
    _uni = pd.DataFrame(_uni); CLIN_A = [c for c in CLIN if flat(nice(c)) in set(_uni[_uni.decision == "KEPT"].variable)]
    _uni.round(4).to_csv(os.path.join(a.out, "clinical_univariable_screen.csv"), index=False)
    print(f"Univariable screen (each clinical candidate tested alone by Cox; kept if p < {a.p_uni}; kept variables entered together):"); print(_uni.round(4).to_string(index=False)); print("KEPT:", [flat(nice(c)) for c in CLIN_A])
else:
    CLIN_A = stepwise(CLIN, log_title="Stepwise, clinical only")
fitA = fit(CLIN_A)
# ---- the written rule, with the evidence for every candidate: why each clinical variable is in or out
_cs = []
for _c in CLIN:
    try:
        if _c in CLIN_A:
            _rest = [x for x in CLIN_A if x != _c]; _m1 = fit(CLIN_A); _m0 = fit(_rest) if _rest else None
            _lr = 2 * (_m1.log_likelihood_ - _m0.log_likelihood_) if _m0 is not None else _m1.log_likelihood_ratio_test().test_statistic
            _cs.append(dict(variable=flat(nice(_c)), decision="KEPT", p_LR=stats.chi2.sf(_lr, 1), meaning="p when this variable is taken out of the final clinical model (small = it matters)"))
        else:
            _m1 = fit(CLIN_A + [_c]); _lr = 2 * (_m1.log_likelihood_ - fitA.log_likelihood_)
            _cs.append(dict(variable=flat(nice(_c)), decision="NOT ADDED", p_LR=stats.chi2.sf(_lr, 1), meaning="p when this variable is added to the final clinical model (p >= " + str(a.p_in) + " = does not enter)"))
    except Exception:
        _cs.append(dict(variable=flat(nice(_c)), decision="KEPT" if _c in CLIN_A else "NOT ADDED", p_LR=np.nan, meaning="could not be evaluated"))
_cs = pd.DataFrame(_cs); _cs.to_csv(os.path.join(a.out, "clinical_selection_rule_evidence.csv"), index=False)
print(f"\nRULE: " + (f"each clinical candidate is tested alone by Cox and kept if p < {a.p_uni}; the kept variables are entered together" if a.clin_select == "univariable" else f"a clinical variable is added if its likelihood-ratio p < {a.p_in} and removed if its Wald p > {a.p_out}") + f"; imaging markers are not used. Evidence for each of the {len(CLIN)} candidates:\n" + _cs.drop(columns="meaning").round(4).to_string(index=False))

# ---------------------------------------------------------------- S5 univariate table (each feature on its own; descriptive, not used for selection)
print("\n=== S5. Univariate analysis: each imaging feature on its own, and added to the clinical baseline ===")
def bh(p):
    p = np.asarray(p); o = np.argsort(p); q = p[o] * len(p) / (np.arange(len(p)) + 1); q = np.minimum.accumulate(q[::-1])[::-1]; out = np.empty_like(q); out[o] = np.minimum(q, 1); return out
ur = []
for c in ["ttv_sd"] + FE:
    m0 = fit([c]); s0 = m0.summary.loc[c]
    ms = CoxPHFitter(strata=["cohort"]).fit(df[[c, "cohort", "duration", "event"]], "duration", "event"); ss = ms.summary.loc[c]
    mA = fit([c] + CLIN_A); sA = mA.summary.loc[c]
    ur.append({"feature": flat(nice(c)), "HR_alone_pooled": s0["exp(coef)"], "p_alone_pooled": s0["p"], "HR_alone_within_cohort": ss["exp(coef)"], "p_alone_within_cohort": ss["p"],
               "HR_adj_clinical": sA["exp(coef)"], "p_adj_clinical": sA["p"], "LR_p_vs_clinical": stats.chi2.sf(2 * (mA.log_likelihood_ - fitA.log_likelihood_), 1)})
ur = pd.DataFrame(ur); ur["FDR_adj_clinical"] = bh(ur.p_adj_clinical.values); ur.round(5).to_csv(os.path.join(a.out, "univariate_all_features.csv"), index=False)
print(ur[["feature", "HR_alone_pooled", "p_alone_pooled", "HR_adj_clinical", "p_adj_clinical", "FDR_adj_clinical"]].round(4).to_string(index=False))
print(f"  {int((ur.p_adj_clinical < 0.05).sum())} of {len(ur)} imaging variables are significant (p < 0.05) when added to the clinical baseline on their own; {int((ur.FDR_adj_clinical < 0.05).sum())} after FDR.")

# ---------------------------------------------------------------- penalised score building
def enet_fit(t, cols, lam, forced, l1, thr):
    pen = np.array([0.0 if c in forced else lam for c in cols])
    try:
        m = CoxPHFitter(penalizer=pen, l1_ratio=l1, strata=["cohort"]).fit(t[cols + ["cohort", "duration", "event"]], "duration", "event"); b = m.params_.loc[cols].values.copy()
    except Exception:
        return None
    b[(np.abs(b) < thr) & ~np.isin(cols, list(forced))] = 0.0
    return b
def best_lambda(t, cols, forced, grid, l1, thr):
    sc = {lam: [] for lam in grid}
    for tr, te in StratifiedKFold(3, shuffle=True, random_state=a.seed).split(t, strat_lab(t)):
        for lam in grid:
            b = enet_fit(t.iloc[tr], cols, lam, forced, l1, thr); v = t.iloc[te]
            sc[lam].append(0.5 if b is None else cstrat(v, v[cols].values @ b))
    return max(grid, key=lambda lam: (round(np.mean(sc[lam]), 6), lam))
def univ_select(t, cols):
    sel = []
    for c in cols:
        try: p = CoxPHFitter(strata=["cohort"]).fit(t[[c, "cohort", "duration", "event"]], "duration", "event").summary.loc[c, "p"]
        except Exception: p = 1.0
        if p < a.univ_p: sel.append(c)
    return sel
def univ_fit(t, cols, sel):
    b = pd.Series(0.0, index=cols)
    if not sel: return b.values
    try: m = CoxPHFitter(strata=["cohort"]).fit(t[sel + ["cohort", "duration", "event"]], "duration", "event")
    except Exception: m = CoxPHFitter(penalizer=0.01, strata=["cohort"]).fit(t[sel + ["cohort", "duration", "event"]], "duration", "event")
    b[sel] = m.params_.loc[sel].values; return b.values
def fold_job(method, tr, te, cols, forced, r_):
    t = df.iloc[tr]; Xte = df.iloc[te][cols].values
    if method in ("enet", "lasso"):
        l1v = 1.0 if method == "lasso" else a.l1
        lam = best_lambda(t, cols, forced, GRID, l1v, a.coef_thr); b = enet_fit(t, cols, lam, forced, l1v, a.coef_thr); b = np.zeros(len(cols)) if b is None else b
        return r_, te, Xte @ b, lam, b != 0
    if method == "ridge":
        lam = best_lambda(t, cols, forced, RGRID, 0.0, 0.0); b = enet_fit(t, cols, lam, forced, 0.0, 0.0); b = np.zeros(len(cols)) if b is None else b
        return r_, te, Xte @ b, lam, np.ones(len(cols), bool)
    if method == "univ":
        sel = univ_select(t, cols); b = univ_fit(t, cols, sel); return r_, te, Xte @ b, np.nan, np.array([c in sel for c in cols])
    if method == "rsf":
        m = RandomSurvivalForest(n_estimators=a.rsf_trees, min_samples_leaf=20, max_features="sqrt", n_jobs=1, random_state=a.seed + r_).fit(t[cols].values, Surv.from_arrays(t.event.astype(bool).values, t.duration.values))
        lp = np.log(np.clip(m.predict(Xte), 1e-9, None)); lp = (lp - lp.mean()) / (lp.std() if lp.std() > 0 else 1)
        return r_, te, lp, np.nan, np.zeros(len(cols), bool)
def build(cols, forced, tag, method="enet"):
    jobs = []
    for r_ in range(a.reps):
        for tr, te in StratifiedKFold(a.folds, shuffle=True, random_state=a.seed + r_).split(df, strat_lab(df)): jobs.append((method, tr, te, cols, forced, r_))
    res = Parallel(n_jobs=a.jobs)(delayed(fold_job)(*j) for j in jobs)
    o = np.zeros((a.reps, len(df))); lams = []; sel = np.zeros(len(cols))
    for r_, te, lp, lam, s_ in res:
        o[r_, te] = lp; sel += s_
        if not np.isnan(lam): lams.append(lam)
    s = o.mean(axis=0); s = (s - s.mean()) / (s.std() if s.std() > 0 else 1); freq = pd.Series(sel / len(res), index=cols)
    lam = pd.Series(lams).mode().max() if lams else np.nan
    if method in ("enet", "lasso"):
        l1v = 1.0 if method == "lasso" else a.l1
        stable = [c for c in cols if freq[c] >= a.stab or c in forced]; b = enet_fit(df, stable, lam, forced, l1v, a.coef_thr) if stable else None
        w = pd.Series(b if b is not None else np.zeros(len(stable)), index=stable)
    elif method == "ridge":
        stable = list(cols); b = enet_fit(df, stable, lam, [], 0.0, 0.0); w = pd.Series(b if b is not None else np.zeros(len(stable)), index=stable)
    elif method == "univ":
        stable = [c for c in cols if freq[c] >= a.stab]; w = pd.Series(univ_fit(df, stable, stable), index=stable) if stable else pd.Series(dtype=float)
    else:
        stable = []; w = pd.Series(dtype=float)
    print(f"  {tag}: penalty most often chosen = {lam}; used in >= {a.stab:.0%} of {len(res)} fits: {len(stable)} features" if method in ("enet", "lasso", "univ") else f"  {tag}: done ({len(res)} fits)")
    return s, freq, w, lam

# ---------------------------------------------------------------- S2/S3 scores, all methods
print(f"\nBuilding scores: {a.reps} x {a.folds}-fold outer CV, strata = cohort x event. Methods: {METHODS}")
if not HAVE_RSF: print("  (scikit-survival is not installed, so the random survival forest is skipped; the other methods run normally)")
SC, W, FQ = {}, {}, {}
for m_ in METHODS:
    print(f"- {MNAME[m_]}")
    SC["c_" + m_], FQ["c_" + m_], W["c_" + m_], _ = build(["ttv_std"] + POOL, [], "combined score (TTV in the pool, nothing forced)", m_)
    SC["m_" + m_], FQ["m_" + m_], W["m_" + m_], _ = build(POOL, [], "morphology score (no TTV)", m_)
print(f"- {NET} Cox, TTV forced in (as in the earlier run, for comparison only)")
SC["c_enet_forced"], FQ["c_enet_forced"], W["c_enet_forced"], _ = build(["ttv_std"] + POOL, ["ttv_std"], "combined score (TTV forced in)", "enet")
for m_ in FULLM:
    print(f"- {MNAME['full_' + m_]}")
    SC["c_full_" + m_], FQ["c_full_" + m_], W["c_full_" + m_], _ = build(["ttv_std"] + FE, [], f"combined score, TTV + all {len(FE)} features", m_)
for k, s in SC.items(): df[k] = s
df["d3_sd"], df["morph_sd"] = df["c_" + MM], df["m_" + MM]
pd.DataFrame({"selection_share": FQ["m_" + MM], "final_weight": W["m_" + MM]}).rename(index=lambda c: flat(nice(c))).round(4).to_csv(os.path.join(a.out, "morphology_selection_stability.csv"))
pd.DataFrame({"selection_share": FQ["c_" + MM], "final_weight": W["c_" + MM]}).rename(index=lambda c: flat(nice(c))).round(4).to_csv(os.path.join(a.out, "3d_score_selection_stability.csv"))
for lab, s in (("morphology score", df.morph_sd), ("3D score", df.d3_sd), ("TTV", df.ttv_sd)):
    print(f"  out-of-fold C-index alone, {lab}: pooled = {concordance_index(df.duration, -s, df.event):.3f}; within-cohort (weighted) = {cstrat(df, s.values):.3f}")
print("\nFinal weights of the MAIN 3D score (TTV competes with every morphology feature):")
print(pd.DataFrame({"selection_share": FQ["c_" + MM], "final_weight": W["c_" + MM]}).rename(index=lambda c: flat(nice(c))).round(3).sort_values("selection_share", ascending=False).to_string())

# ---------------------------------------------------------------- S1 stepwise variant: TTV + all individual features + clinical
print("\n=== S1. Stepwise variant: ONE stepwise Cox over TTV + all individual 3D features + the 12 clinical variables ===")
S1cands = ["ttv_sd"] + FE + CLIN
S1 = stepwise(S1cands, log_title=f"Stepwise over {len(S1cands)} candidates (1 TTV + {len(FE)} 3D features + {len(CLIN)} clinical)")
S1_ttv_added = "ttv_sd" not in S1
mS1, rS1 = table(S1)
S1_forced = {"ttv_sd": table(S1 + ["ttv_sd"])[1].iloc[-1]} if S1_ttv_added else {}
img_S1 = [flat(nice(c)) for c in S1 if c == "ttv_sd" or c in FE]
def _disc(forced): return " ".join(f"{flat(nice(c))} was removed automatically by the stepwise rule (its HR if forced into the final model: {x.HR:.2f}, 95% CI {x.lo:.2f}-{x.hi:.2f}, p = {x.p:.2g})." for c, x in forced.items())
print(rS1.assign(variable=rS1.variable.map(flat)).round(4).to_string(index=False)); print(f"  apparent C = {mS1.concordance_index_:.3f} (selection not cross-validated, so optimistic)")
if S1_forced: print("  " + _disc(S1_forced))
# ---------------------------------------------------------------- S6 written protocol (univariate -> stepwise -> final model)
print("\n=== S6. Written protocol: univariate Cox for EVERY candidate -> significant ones go into one stepwise -> final model ===")
P1c = ["ttv_sd", "morph_sd"] + CLIN
_u = []
for c in P1c:
    s_ = fit([c]).summary.loc[c]; _u.append({"variable": flat(nice(c)), "HR": s_["exp(coef)"], "p": s_["p"], "enters_stepwise (p<0.05)": bool(s_["p"] < 0.05)})
_u = pd.DataFrame(_u); _u.round(5).to_csv(os.path.join(a.out, "protocol_univariate.csv"), index=False); print(_u.round(4).to_string(index=False))
P1pool = [c for c, e in zip(P1c, _u["enters_stepwise (p<0.05)"]) if e]
P1 = stepwise(P1pool, log_title=f"Stepwise over the {len(P1pool)} candidates that were significant in the univariate step")
P1_add = [c for c in ("ttv_sd", "morph_sd") if c not in P1]
mP1, rP1 = table(P1); P1_forced = {c: table(P1 + [c])[1].iloc[-1] for c in P1_add}
print(rP1.assign(variable=rP1.variable.map(flat)).round(4).to_string(index=False)); print(f"  apparent C = {mP1.concordance_index_:.3f} (selection not cross-validated, so optimistic)")
if P1_forced: print("  " + _disc(P1_forced))
pd.DataFrame([dict(model=m_, variable=flat(nice(c)), HR=x.HR, lo=x.lo, hi=x.hi, p=x.p) for m_, f_ in (("S1", S1_forced), ("S6", P1_forced)) for c, x in f_.items()]).round(5).to_csv(os.path.join(a.out, "removed_imaging_variables_if_forced_in.csv"), index=False)
# ---------------------------------------------------------------- models and tests
MODELS = [("A", "Clinical baseline", CLIN_A), ("B", "Clinical + TTV", ["ttv_sd"] + CLIN_A), ("C", "Clinical + morphology score", ["morph_sd"] + CLIN_A),
          ("D", "Clinical + 3D score (TTV in the pool)", ["d3_sd"] + CLIN_A), ("E", "Clinical + TTV + morphology score", ["ttv_sd", "morph_sd"] + CLIN_A)]
fits, rows, tab = {}, {}, []
for k, ttl, v in MODELS:
    m, r = table(v); fits[k] = m; rows[k] = r
    tab.append({"model": k, "description": ttl, "variables": ", ".join(flat(nice(x)) for x in v), "apparent_C": round(m.concordance_index_, 3), "cv_C": round(cv_c(v), 3)})
tab = pd.DataFrame(tab); print("\nC-index (apparent = in-sample; cv_C = repeated 5-fold):"); print(tab[["model", "description", "apparent_C", "cv_C"]].to_string(index=False))
print("\nLikelihood-ratio tests (pooled, no treatment term):")
for lab, big, small in (("TTV added to clinical", ["ttv_sd"] + CLIN_A, CLIN_A), ("morphology score added to clinical", ["morph_sd"] + CLIN_A, CLIN_A), ("3D score added to clinical", ["d3_sd"] + CLIN_A, CLIN_A),
                        ("morphology score added to clinical + TTV", ["ttv_sd", "morph_sd"] + CLIN_A, ["ttv_sd"] + CLIN_A), ("TTV added to clinical + morphology score", ["ttv_sd", "morph_sd"] + CLIN_A, ["morph_sd"] + CLIN_A),
                        ("TTV + morphology score together added to clinical", ["ttv_sd", "morph_sd"] + CLIN_A, CLIN_A)):
    st, d_, p = lrt(big, small); print(f"  {lab}: chi2 = {st:.2f}, df = {d_}, p = {p:.4g}")
print(f"  Spearman rho (TTV, morphology score) = {stats.spearmanr(df.ttv_sd, df.morph_sd)[0]:.2f}; (TTV, 3D score) = {stats.spearmanr(df.ttv_sd, df.d3_sd)[0]:.2f}")
print("\nEACH marker on its own, added to the same clinical baseline (independence from the clinical variables; markers do not compete):")
_each = pd.concat([rows[k][rows[k].variable.isin([L["ttv_sd"], L["morph_sd"], L["d3_sd"]])].assign(model=d_) for k, d_ in (("B", "Clinical + TTV"), ("C", "Clinical + morphology score"), ("D", "Clinical + 3D score"))])
print(_each.assign(variable=_each.variable.map(flat))[["model", "variable", "HR", "lo", "hi", "p"]].round(4).to_string(index=False)); _each.round(4).to_csv(os.path.join(a.out, "each_marker_with_clinical.csv"), index=False)

V1 = ["d3_sd"] + CLIN_A; m1, r1 = table(V1); fits["F1"] = m1; rows["F1"] = r1
V2 = ["ttv_sd", "morph_sd"] + CLIN_A; m2, r2 = table(V2); fits["F2"] = m2; rows["F2"] = r2
fits["S1"] = mS1; rows["S1"] = rS1; fits["P1"] = mP1; rows["P1"] = rP1
for k, v, d_ in (("F1", V1, "FIGURE 1 final (combined 3D score)"), ("F2", V2, "FIGURE 2 final (TTV and morphology separate)"), ("S1", S1, "STEPWISE variant final (TTV + all features + clinical; not cross-validated)"),
                 ("P1", P1, "PROTOCOL final (univariate -> stepwise over TTV, morphology score, clinical; not cross-validated)")):
    tab = pd.concat([tab, pd.DataFrame([{"model": k, "description": d_, "variables": ", ".join(flat(nice(x)) for x in v), "apparent_C": round(fits[k].concordance_index_, 3), "cv_C": round(cv_c(v), 3)}])], ignore_index=True)
for k in ("F1", "F2"): print(f"\n{'Figure 1' if k == 'F1' else 'Figure 2'} final model:"); print(rows[k].assign(variable=rows[k].variable.map(flat)).round(4).to_string(index=False)); print(f"  apparent C = {fits[k].concordance_index_:.3f}, cross-validated C = {tab.set_index('model').loc[k, 'cv_C']:.3f}")
print("\nFor the record: stepwise with the markers forced in (clinical set that would be chosen if the imaging markers were present):")
V1s = stepwise(CLIN, forced=["d3_sd"], log_title="  3D score forced in"); V2s = stepwise(CLIN, forced=["ttv_sd", "morph_sd"], log_title="  TTV and morphology forced in")
pd.DataFrame({"set": ["clinical-only baseline (USED in both figures)", "stepwise with 3D score forced in (record)", "stepwise with TTV + morphology forced in (record)"],
              "clinical_variables": [", ".join(nice(c) for c in CLIN_A), ", ".join(nice(c) for c in CLIN if c in V1s), ", ".join(nice(c) for c in CLIN if c in V2s)]}).to_csv(os.path.join(EX, "clinical_sets_compared.csv"), index=False)
mt = fit(["ttv_log10"] + [c for c in V2 if c != "ttv_sd"]).summary.loc["ttv_log10"]
print(f"For the text: TTV per 10-fold increase (same variables as Figure 2): HR {mt['exp(coef)']:.2f} (95% CI {mt['exp(coef) lower 95%']:.2f}-{mt['exp(coef) upper 95%']:.2f})")
tab.to_csv(os.path.join(a.out, "cindex_models.csv"), index=False); pd.concat([r.assign(model=k) for k, r in rows.items()]).round(4).to_csv(os.path.join(a.out, "cox_models_all.csv"), index=False)
df[["pid", "cohort", "ttv_sd", "morph_sd", "d3_sd"]].to_csv(os.path.join(a.out, "patient_scores.csv"), index=False)
print("\nC-index of each score WITHIN each treatment cohort (is the signature stable across cohorts?):")
_cc = []
for c_ in COHS:
    d_ = df[df.cohort == c_]; ci = lambda lp: concordance_index(d_.duration, -np.asarray(lp), d_.event)
    _cc.append({"cohort": c_, "n": len(d_), "events": int(d_.event.sum()), "C_TTV": ci(d_.ttv_sd), "C_morphology_score": ci(d_.morph_sd), "C_3D_score": ci(d_.d3_sd),
                "C_clinical_baseline": ci(fits["A"].predict_log_partial_hazard(d_)), "C_clinical_plus_3D_score": ci(fits["D"].predict_log_partial_hazard(d_))})
_cc = pd.DataFrame(_cc); _cc.round(4).to_csv(os.path.join(a.out, "score_c_index_by_cohort.csv"), index=False); print(_cc.round(3).to_string(index=False))

# ---------------------------------------------------------------- S4 methods comparison
print("\n=== S4. Different statistical methods: same pool, same folds, same clinical baseline ===")
MC = []
for m_ in METHODS + COMB_ONLY:
    cs = "c_" + m_
    if df[cs].std() > 1e-9:
        mm, rr = table([cs] + CLIN_A); df["_x"] = df[cs]; r0 = rr.iloc[0]; st, d_, p_lr = lrt([cs] + CLIN_A, CLIN_A)
        MC.append(dict(method=m_, setting="combined", marker="3D score (TTV in the pool)", HR=r0.HR, lo=r0.lo, hi=r0.hi, p=r0.p, LR_p_vs_clinical=p_lr, rho_with_TTV=stats.spearmanr(df.ttv_sd, df[cs])[0],
                       C_within_cohort_alone=cstrat(df, df[cs].values), features_used=int((W[cs] != 0).sum()) if len(W[cs]) else np.nan))
    else: print(f"  {MNAME[m_]}: combined score is constant (no features selected), skipped")
    if m_ in COMB_ONLY: continue
    ms = "m_" + m_
    if df[ms].std() > 1e-9:
        mm, rr = table(["ttv_sd", ms] + CLIN_A); st, d_, p_j = lrt(["ttv_sd", ms] + CLIN_A, CLIN_A); _, _, p_t = lrt(["ttv_sd", ms] + CLIN_A, [ms] + CLIN_A); _, _, p_m = lrt(["ttv_sd", ms] + CLIN_A, ["ttv_sd"] + CLIN_A)
        for i, (lab, pp) in enumerate((("TTV (with morphology score)", p_t), ("Morphology score (with TTV)", p_m))):
            r0 = rr.iloc[i]; MC.append(dict(method=m_, setting="separate", marker=lab, HR=r0.HR, lo=r0.lo, hi=r0.hi, p=r0.p, LR_p_vs_clinical=p_j, rho_with_TTV=stats.spearmanr(df.ttv_sd, df[ms])[0],
                                            C_within_cohort_alone=cstrat(df, df[ms].values), features_used=int((W[ms] != 0).sum()) if len(W[ms]) else np.nan))
            MC[-1]["LR_p_marker_given_other"] = pp
        mm1, rr1 = table([ms] + CLIN_A); r0 = rr1.iloc[0]; _, _, p_alone = lrt([ms] + CLIN_A, CLIN_A)
        MC.append(dict(method=m_, setting="morphology alone", marker="Morphology score (no TTV in the model)", HR=r0.HR, lo=r0.lo, hi=r0.hi, p=r0.p, LR_p_vs_clinical=p_alone, rho_with_TTV=stats.spearmanr(df.ttv_sd, df[ms])[0],
                       C_within_cohort_alone=cstrat(df, df[ms].values), features_used=int((W[ms] != 0).sum()) if len(W[ms]) else np.nan))
    else: print(f"  {MNAME[m_]}: morphology score is constant (no features selected), skipped")
MC = pd.DataFrame(MC); MC["method_name"] = MC.method.map(MNAME); MC.round(5).to_csv(os.path.join(a.out, "methods_comparison.csv"), index=False)
print(MC[["method_name", "setting", "marker", "HR", "lo", "hi", "p", "LR_p_vs_clinical", "rho_with_TTV", "C_within_cohort_alone"]].round(4).to_string(index=False))

# ---------------------------------------------------------------- extras, kept separate: treatment-adjusted and per-cohort
print("\n=== EXTRA (kept separate, not in the main figures): treatment-adjusted and per-cohort fits ===")
ex_adj, ex_coh = [], []
for k, v in (("Figure 1 variables", V1), ("Figure 2 variables", V2)):
    _, r = table(v, coh=True); ex_adj.append(r.assign(model=k, adjustment="treatment cohort added (RFA, TACE vs OP)"))
    for c_ in COHS:
        d_ = df[df.cohort == c_]; vv = [x for x in v if d_[x].nunique() > 1]
        m = CoxPHFitter().fit(d_[vv + ["duration", "event"]], "duration", "event"); s = m.summary
        ex_coh.append(pd.DataFrame({"variable": [nice(x) for x in vv], "HR": s.loc[vv, "exp(coef)"].values, "lo": s.loc[vv, "exp(coef) lower 95%"].values, "hi": s.loc[vv, "exp(coef) upper 95%"].values, "p": s.loc[vv, "p"].values}).assign(model=k, cohort=c_, n=len(d_), events=int(d_.event.sum())))
ex_adj = pd.concat(ex_adj); ex_coh = pd.concat(ex_coh); ex_adj.round(4).to_csv(os.path.join(EX, "treatment_adjusted.csv"), index=False); ex_coh.round(4).to_csv(os.path.join(EX, "per_cohort.csv"), index=False)
img = [L["ttv_sd"], L["morph_sd"], L["d3_sd"]]
print("Treatment-adjusted, imaging markers:"); print(ex_adj[ex_adj.variable.isin(img)].assign(variable=lambda d: d.variable.map(flat))[["model", "variable", "HR", "lo", "hi", "p"]].round(4).to_string(index=False))
print("Per cohort, imaging markers:"); print(ex_coh[ex_coh.variable.isin(img)].assign(variable=lambda d: d.variable.map(flat))[["model", "cohort", "n", "events", "variable", "HR", "lo", "hi", "p"]].round(4).to_string(index=False))

# ---------------------------------------------------------------- figures
RED, ORG, GRY, BLU, INK, MUT = "#d6574a", "#e08a12", "#8a8a8a", "#3b6ea5", "#111111", "#888888"
colr = lambda p: RED if p < 0.001 else ORG if p < 0.05 else GRY; star = lambda p: "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"
def forest(ax, r, fs=15, tfs=13.5, GAP=1.35, xfs=13, lfs=14, ms=11):
    n = len(r); lo, hi = min(0.9, r.lo.min() * 0.92), max(1.1, r.hi.max() * 1.05)
    for i, x in r.reset_index(drop=True).iterrows():
        y = (n - 1 - i) * GAP; c = colr(x.p)
        ax.plot([x.lo, x.hi], [y, y], color=c, lw=3.0, solid_capstyle="round"); ax.plot(x.HR, y, "o", color=c, ms=ms, mec="white", mew=1.2)
        ax.text(1.03, y, f"{x.HR:.2f} ({x.lo:.2f}–{x.hi:.2f}) {star(x.p)}", transform=ax.get_yaxis_transform(), va="center", fontsize=tfs, color=INK)
    ax.axvline(1, color="#777", ls="--", lw=1.8); ax.set_xscale("log"); ax.set_xlim(lo, hi); ax.xaxis.set_minor_locator(NullLocator())
    tk = [1.0]
    for t in (0.5, 0.8, 1.25, 1.5, 2, 3, 5, 10, 20, 50, 100):
        if lo <= t <= hi and all(abs(np.log(t / k)) > 0.18 * np.log(hi / lo) for k in tk): tk.append(t)
    tk.sort(); ax.xaxis.set_major_locator(FixedLocator(tk)); ax.xaxis.set_major_formatter(FixedFormatter([f"{t:g}" if t != 1 else "1.0" for t in tk]))
    ax.set_yticks([i * GAP for i in range(n)]); ax.set_yticklabels(r.variable.tolist()[::-1], fontsize=fs); ax.set_ylim(-0.8 * GAP, (n - 1) * GAP + 0.8 * GAP); ax.tick_params(axis="x", labelsize=xfs)
    ax.set_xlabel("Hazard ratio (95% CI)", fontsize=lfs); ax.spines[["top", "right"]].set_visible(False)
def draw(r, cf, freq, titleA, titleB, fname, cinfo, note, bold=(), divider=None):
    if a.minimal and not fname.startswith("Fig_3d_composite_cox"): return
    note = note.replace("overall survival", ENDP).replace("OP + RFA + TACE", COHTXT)
    n = len(r); H = max(10.2, 0.62 * n + 5.6)
    fig = plt.figure(figsize=(18.5, H), facecolor="white")
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 0.95], wspace=1.05, left=0.19, right=0.985, top=1 - 0.8 / H, bottom=3.4 / H)
    ax = fig.add_subplot(gs[0, 0]); forest(ax, r); ax.set_title(titleA, loc="left", fontsize=15, fontweight="bold", color=INK)
    if divider is not None: ax.axhline(((n - 1 - divider) + (n - 1 - divider - 1)) / 2 * 1.35, color="#999", lw=1.2, ls=":")
    for t in ax.get_yticklabels():
        if t.get_text() in bold: t.set_fontweight("bold")
    ax.annotate(cinfo, (0.5, 0.0), xycoords="axes fraction", xytext=(0, -52), textcoords="offset points", ha="center", va="top", fontsize=13, color=MUT)
    fig.legend(handles=[Patch(color=RED, label="p < 0.001"), Patch(color=ORG, label="p < 0.05"), Patch(color=GRY, label="Not significant")], loc="lower center", bbox_to_anchor=(0.42, 1.95 / H), ncol=3, fontsize=11.5, frameon=False)
    bx = fig.add_subplot(gs[0, 1])
    if cf is not None and len(cf):
        cf = cf.reindex(cf.abs().sort_values(ascending=False).index[:20]).sort_values(); y = np.arange(len(cf))
        bx.barh(y, cf.values, color=[RED if v > 0 else BLU for v in cf.values], height=0.7); bx.axvline(0, color="#555", lw=1)
        bx.set_yticks(y); bx.set_yticklabels([f"{flat(nice(c))} ({freq[c]:.0%})" for c in cf.index], fontsize=11.5); bx.tick_params(axis="x", labelsize=12)
        bx.set_xlabel("Weight (log hazard ratio per 1 SD)", fontsize=13); bx.spines[["top", "right"]].set_visible(False); bx.set_title(titleB, loc="left", fontsize=15, fontweight="bold", color=INK)
    else: bx.axis("off")
    fig.text(0.5, 0.012, "\n".join(textwrap.fill(p, 190) for p in note.split("\n")), ha="center", va="bottom", fontsize=9.6, color=MUT)
    for e in ("png", "tiff", "pdf"): fig.savefig(os.path.join(a.out, f"{fname}.{e}"), dpi=300, facecolor="white")
    plt.close(fig)
units = ("Tumor number per additional tumor, BCLC per stage, age per year, sex male vs female, albumin per 1 g/dL, bilirubin and AFP per 10-fold increase, platelets per 100 x10^9/L, INR per 0.1, manual tumor diameter per 1 cm, HBsAg and HCV positive vs negative. "
         "C-index = apparent (in-sample); cross-validated value in parentheses.")
if a.no_select:
    clin_rule = ("Clinical variables: the prespecified set (" + ", ".join(flat(nice(c)).lower() if i else flat(nice(c)) for i, c in enumerate(CLIN_A)) + "), entered together without any selection and used in both figures and in every model comparison; a clinical variable can be non-significant once an imaging marker is added. ")
elif a.clin_select == "univariable":
    clin_rule = (f"Clinical variables: each prespecified candidate was tested alone by Cox regression (clinical data only, before any imaging marker); those with p < {a.p_uni} were entered together without further elimination; the same set is used in every model comparison, so a clinical variable can be non-significant once an imaging marker is added. ")
else:
    _n = len(CLIN); _cand = (f"the {_n} prespecified candidates" if _n == 12 else f"the {_n} prespecified candidates remaining after the stated exclusion of {12 - _n} clinical variables")
    clin_rule = ("Clinical variables: those retained by bidirectional stepwise selection (enter p < " + str(a.p_in) + ", remove p > " + str(a.p_out) + ") among " + _cand + " using clinical data alone, before any imaging marker was added; "
                 "the same set is used in both figures and in every model comparison, so a clinical variable can be non-significant once an imaging marker is added. ")
common = (f"Pooled Cox model for overall survival (OP + RFA + TACE, no treatment term). Scores were built from {len(POOL)} of the {len(FE)} prespecified 3D morphology features (near-duplicates removed, |r| > {a.r}) by an out-of-fold "
          f"{NET if NET == 'LASSO' else NET.lower()} Cox model stratified by treatment cohort (repeated {a.folds}-fold, penalty by inner cross-validation); clinical variables were not used to build the scores. Bars in panel B: weights of features used in >= {a.stab:.0%} of the fits (share in brackets); these are penalised (shrunken) weights, so their size is not comparable with the hazard ratio in panel A, which is per 1 SD of the final standardised score. ")
cinfo = lambda k: f"N = {len(df):,}, Events = {int(df.event.sum())}, C-index = {fits[k].concordance_index_:.2f} (cross-validated {tab.set_index('model').loc[k, 'cv_C']:.2f})"
draw(r1, W["c_" + MM], FQ["c_" + MM], "A   3D score + clinical variables", "B   3D score: feature weights", "Fig_3d_composite_cox", cinfo("F1"),
     common + "3D score = one score from the pool of TTV and the morphology features together; TTV is penalised like every other feature (nothing is forced), entered per 1 SD. " + clin_rule + units)
draw(r2, W["m_" + MM], FQ["m_" + MM], "A   TTV and morphology score together in one model + clinical variables", "B   Morphology score: feature weights", "Fig_ttv_and_morphology_separate_cox", cinfo("F2"),
     common + f"TTV = {TTVU}; the morphology score is per 1 SD. TTV and the morphology score (built without TTV, by the same procedure) were both entered in the model (always shown, whatever their p-value). " + clin_rule + units)
# ---- one figure per dataset (OP, RFA, TACE): the SAME 3D score (built once, out-of-fold, on all patients) and the SAME clinical variables, Cox refitted inside each dataset
for _c in sorted(df.cohort.unique()):
    _d = df[df.cohort == _c].reset_index(drop=True); _V = ["d3_sd"] + CLIN_A
    try:
        _m = CoxPHFitter().fit(_d[_V + ["duration", "event"]], "duration", "event"); _s = _m.summary
        _r = pd.DataFrame({"variable": [nice(x) for x in _V], "HR": _s.loc[_V, "exp(coef)"].values, "lo": _s.loc[_V, "exp(coef) lower 95%"].values, "hi": _s.loc[_V, "exp(coef) upper 95%"].values, "p": _s.loc[_V, "p"].values})
        _pr = np.zeros(len(_d)); _sl = (_d.event.astype(int).astype(str)).values
        for _tr, _te in StratifiedKFold(5, shuffle=True, random_state=100).split(_d, _sl):
            _pr[_te] = CoxPHFitter().fit(_d.iloc[_tr][_V + ["duration", "event"]], "duration", "event").predict_partial_hazard(_d.iloc[_te][_V]).values
        _cvc = concordance_index(_d.duration, -_pr, _d.event)
        draw(_r, W["c_" + MM], FQ["c_" + MM], f"A   {_c}: 3D score + clinical variables", "B   3D score: feature weights", f"Fig_3d_composite_cox_{_c}",
             f"{_c}: N = {len(_d):,}, Events = {int(_d.event.sum())}, C-index = {_m.concordance_index_:.2f} (cross-validated {_cvc:.2f})",
             f"Cox model for overall survival in the {_c} dataset only (no treatment term needed). The 3D score is the same out-of-fold score built once on all patients (OP + RFA + TACE) from {len(POOL)} of the {len(FE)} prespecified 3D features plus TTV, "
             f"entered per 1 SD; panel B shows its weights from that pooled build. Clinical variables are the same set as in the pooled figure (selected on all patients using clinical data alone) and are refitted within this dataset. " + units)
        print(f"Per-dataset figure {_c}: N = {len(_d)}, events = {int(_d.event.sum())}, 3D score HR {_r.HR.iloc[0]:.2f} ({_r.lo.iloc[0]:.2f}-{_r.hi.iloc[0]:.2f}), p = {_r.p.iloc[0]:.2g}; C-index {_m.concordance_index_:.3f} (cross-validated {_cvc:.3f})")
    except Exception as _e:
        print(f"Per-dataset figure {_c}: could not be fitted ({_e})")
# ---- each marker ON ITS OWN added to the clinical variables, inside each dataset (markers do not compete)
_sm = []
for _c in sorted(df.cohort.unique()):
    _d = df[df.cohort == _c].reset_index(drop=True)
    for _lab, _mk in (("TTV", "ttv_sd"), ("Morphology score", "morph_sd"), ("3D score", "d3_sd")):
        try:
            _V = [_mk] + CLIN_A; _m = CoxPHFitter().fit(_d[_V + ["duration", "event"]], "duration", "event"); _s = _m.summary.loc[_mk]
            _b = CoxPHFitter().fit(_d[CLIN_A + ["duration", "event"]], "duration", "event"); _lr = 2 * (_m.log_likelihood_ - _b.log_likelihood_)
            _sm.append(dict(dataset=_c, n=len(_d), events=int(_d.event.sum()), marker=_lab, HR=_s["exp(coef)"], lo=_s["exp(coef) lower 95%"], hi=_s["exp(coef) upper 95%"], p_wald=_s["p"], p_LR=stats.chi2.sf(_lr, 1)))
        except Exception as _e:
            _sm.append(dict(dataset=_c, n=len(_d), events=int(_d.event.sum()), marker=_lab, HR=np.nan, lo=np.nan, hi=np.nan, p_wald=np.nan, p_LR=np.nan))
_sm = pd.DataFrame(_sm); _sm.round(4).to_csv(os.path.join(EX, "per_dataset_each_marker_plus_clinical.csv"), index=False)
print("\nEACH marker on its own + the same clinical variables, within each dataset (TTV per 1 SD of log10 TTV if --ttv_unit sd, else per 10-fold increase):\n" + _sm.round(4).to_string(index=False))
# ---- ONE figure, four panels: TTV + clinical variables, pooled and inside each treatment group (TTV = primary biomarker; same clinical set everywhere)
L["morph_orth_g"] = "Morphology beyond TTV\n(per SD)"
def cv_hold(d_, V, reps=5, folds=5):
    """Held-out C-index: Cox fitted on the training folds (all variables in V together), applied to the held-out fold; out-of-fold predictions pooled; repeated with different fold splits."""
    out = []
    for rp in range(reps):
        pr = np.zeros(len(d_))
        for tr, te in StratifiedKFold(folds, shuffle=True, random_state=100 + rp).split(d_, d_["event"].values):
            mm = CoxPHFitter().fit(d_.iloc[tr][V + ["duration", "event"]], "duration", "event"); pr[te] = mm.predict_log_partial_hazard(d_.iloc[te][V]).values
        out.append(concordance_index(d_["duration"].values, -pr, d_["event"].values))
    return np.array(out)
def cv_hold_nested(d_, mk, reps=5, folds=5):
    """Held-out C-index with the univariable clinical screen REPEATED INSIDE each training fold (p < p_uni, each candidate alone, training fold only).
    marker + clinical: Cox on [marker vars + screened clinical]; clinical only: Cox on screened clinical. Returns (C marker+clinical, C clinical only, selection frequency)."""
    cm, ca = [], []; cnt = {c: 0 for c in CLIN}; nf = 0
    for rp in range(reps):
        pm = np.zeros(len(d_)); pc = np.zeros(len(d_))
        for tr, te in StratifiedKFold(folds, shuffle=True, random_state=100 + rp).split(d_, d_["event"].values):
            dtr, dte = d_.iloc[tr], d_.iloc[te]; sel = []
            for c in CLIN:
                try:
                    if CoxPHFitter().fit(dtr[[c, "duration", "event"]], "duration", "event").summary.loc[c, "p"] < a.p_uni: sel.append(c)
                except Exception: pass
            nf += 1
            for c in sel: cnt[c] += 1
            Vm = mk + sel; pm[te] = CoxPHFitter().fit(dtr[Vm + ["duration", "event"]], "duration", "event").predict_log_partial_hazard(dte[Vm]).values
            if sel: pc[te] = CoxPHFitter().fit(dtr[sel + ["duration", "event"]], "duration", "event").predict_log_partial_hazard(dte[sel]).values
        cm.append(concordance_index(d_["duration"].values, -pm, d_["event"].values)); ca.append(concordance_index(d_["duration"].values, -pc, d_["event"].values))
    return np.array(cm), np.array(ca), pd.Series({flat(nice(c)): cnt[c] / nf for c in CLIN})

def save_single(r, d_, nm, fname):
    """ONE forest plot per image: no panel title, no footnote, no legend; larger fonts. Keeps N / events and the held-out C-index under the axis."""
    n = len(r); HH = 0.66 * n + 3.3; fig = plt.figure(figsize=(15, HH), facecolor="white")
    ax = fig.add_axes([0.30, 2.2 / HH, 0.38, 1 - 2.5 / HH])
    forest(ax, r, fs=19, tfs=18, GAP=1.35, xfs=17, lfs=19, ms=14)
    ax.annotate(f"N = {len(d_):,}, Events = {int(d_.event.sum())}\nHeld-out C-index: with marker {d_.attrs['cv'][0]:.3f}, clinical only {d_.attrs['cv'][1]:.3f}", (0.5, 0.0), xycoords="axes fraction", xytext=(0, -78), textcoords="offset points", ha="center", va="top", fontsize=17, color=MUT)
    for e in ("png", "tiff", "pdf"): fig.savefig(os.path.join(a.out, f"{fname}.{e}"), dpi=300, facecolor="white", bbox_inches="tight")
    plt.close(fig)
def schoenfeld(m, d_, V, nm):
    """Schoenfeld-residual test of the proportional-hazards assumption for the final Cox model of one group (rank time transform)."""
    from lifelines.statistics import proportional_hazard_test
    z = proportional_hazard_test(m, d_[V + ["duration", "event"]], time_transform="rank").summary[["test_statistic", "p"]].rename(columns={"test_statistic": "chi2"})
    z.index = [flat(nice(i)) for i in z.index]; z["group"] = flat(nm); return z
def draw_four_ttv(fname="Fig_ttv_clinical_by_treatment", with_morph=False, combined=False):
    groups = [("Pooled (" + COHTXT + ")", df)] + [(c, df[df.cohort == c].reset_index(drop=True)) for c in COHS]
    res = []
    for nm, d_ in groups:
        d_ = d_.copy()
        if with_morph or combined == "orth":   # residual method INSIDE this group: morphology score minus the part explained by log10 TTV, standardised
            _bb = np.polyfit(d_["ttv_std"], d_["morph_sd"], 1); _rr = d_["morph_sd"] - np.polyval(_bb, d_["ttv_std"]); d_["morph_orth_g"] = (_rr - _rr.mean()) / _rr.std()
        if combined == "orth":   # ONE row: out-of-fold linear predictor of [TTV, morphology beyond TTV] (weights from a Cox model on these two only, no clinical), standardised
            _X = d_[["ttv_sd", "morph_orth_g"]].copy(); _X["duration"] = d_["duration"].values; _X["event"] = d_["event"].values; _lp = np.zeros(len(d_))
            for _tr, _te in StratifiedKFold(5, shuffle=True, random_state=7).split(_X, _X["event"]):
                _lp[_te] = CoxPHFitter().fit(_X.iloc[_tr], "duration", "event").predict_log_partial_hazard(_X.iloc[_te][["ttv_sd", "morph_orth_g"]]).values
            d_["tm_score"] = (_lp - _lp.mean()) / _lp.std(); L["tm_score"] = "Imaging marker:\nTTV + morphology\nbeyond TTV (per SD)"
            if nm.startswith("Pooled"): d_[["pid", "cohort", "tm_score"]].round(6).to_csv(os.path.join(a.out, "patient_oof_marker_pooled.csv"), index=False)   # out-of-fold marker per patient, used by risk_output.py --oof (internal held-out validation)
        V = (["tm_score"] if combined == "orth" else ["d3_sd"] if combined else ["ttv_sd"]) + (["morph_orth_g"] if with_morph else []) + CLIN_A; m = CoxPHFitter().fit(d_[V + ["duration", "event"]], "duration", "event"); sm = m.summary
        r = pd.DataFrame({"variable": [nice(x) for x in V], "HR": sm.loc[V, "exp(coef)"].values, "lo": sm.loc[V, "exp(coef) lower 95%"].values, "hi": sm.loc[V, "exp(coef) upper 95%"].values, "p": sm.loc[V, "p"].values})
        if a.nested_select:
            assert a.clin_select == "univariable" and not a.no_select, "--nested_select needs --clin_select univariable"
            _cm, _ca, _fr = cv_hold_nested(d_, V[:len(V) - len(CLIN_A)]); _fr.rename("fraction_of_training_folds_selected").round(3).to_csv(os.path.join(EX, f"{fname}_{flat(nm).split()[0]}_nested_selection_frequency.csv")); print("   nested screen, fraction of training folds in which each clinical variable was selected (" + flat(nm) + "):", {k: round(v, 2) for k, v in _fr.items()})
        else: _cm = cv_hold(d_, V); _ca = cv_hold(d_, CLIN_A)
        d_.attrs["cv"] = (_cm.mean(), _ca.mean(), (_cm - _ca).mean(), (_cm - _ca).std())
        print(f"   held-out C-index (5-fold x5{', screen repeated in each fold' if a.nested_select else ''}), {flat(nm)}: marker + clinical {_cm.mean():.3f}, clinical only {_ca.mean():.3f}, difference {(_cm - _ca).mean():+.3f}")
        res.append((nm, d_, m, r)); r.assign(group=nm, n=len(d_), events=int(d_.event.sum()), cv_C_marker_plus_clinical=_cm.mean(), cv_C_clinical_only=_ca.mean(), cv_C_difference=(_cm - _ca).mean()).round(4).to_csv(os.path.join(EX, f"{fname}_{flat(nm).split()[0]}.csv"), index=False)
        print(f"{'ONE row TTV + morphology beyond TTV + clinical' if combined == 'orth' else 'Combined TTV + morphology 3D score + clinical' if combined else 'TTV + morphology beyond TTV + clinical' if with_morph else 'TTV + clinical'}, {flat(nm)}: N = {len(d_)}, events = {int(d_.event.sum())}, {'score' if combined else 'TTV'} HR {r.HR.iloc[0]:.2f} ({r.lo.iloc[0]:.2f}-{r.hi.iloc[0]:.2f}), p = {r.p.iloc[0]:.2g}" + (f"; morphology beyond TTV HR {r.HR.iloc[1]:.2f} ({r.lo.iloc[1]:.2f}-{r.hi.iloc[1]:.2f}), p = {r.p.iloc[1]:.2g}" if with_morph else "") + f"; C-index {m.concordance_index_:.3f}")
    if combined == "orth":
        _zs = []
        for nm, d_, m, r in res:
            save_single(r, d_, nm, "Fig4_pooled_imaging_marker" if nm.startswith("Pooled") else f"FigS_{flat(nm).split()[0]}_imaging_marker")
            try: _zs.append(schoenfeld(m, d_, ["tm_score"] + CLIN_A, nm))
            except Exception as ex_: print("  Schoenfeld test failed for", flat(nm), ex_)
        if _zs:
            _z = pd.concat(_zs); _z.round(4).to_csv(os.path.join(a.out, "schoenfeld_test_by_group.csv")); print("\nSCHOENFELD TEST of proportional hazards (p < 0.05 = the effect of that variable changes over follow-up):"); print(_z.round(4).to_string())
    nrow = (len(res) + 1) // 2; n = max(len(r) for _, _, _, r in res); H1 = max(7.5, 0.62 * n + 3.2)
    fig = plt.figure(figsize=(21, nrow * H1 + 3.6), facecolor="white")
    gs = fig.add_gridspec(nrow, 2, wspace=0.85, hspace=0.5, left=0.14, right=0.84, top=1 - 0.7 / (nrow * H1 + 3.6), bottom=3.4 / (nrow * H1 + 3.6))
    for i, (nm, d_, m, r) in enumerate(res):
        ax = fig.add_subplot(gs[i // 2, i % 2]); forest(ax, r, fs=13, tfs=12); ax.set_title(f"{'ABCD'[i]}   {nm}: " + ("TTV + morphology beyond TTV + clinical" if combined == "orth" else "combined TTV + morphology (3D score) + clinical" if combined else "TTV, morphology beyond TTV + clinical" if with_morph else "TTV + clinical variables"), loc="left", fontsize=14.5, fontweight="bold", color=INK)
        if with_morph: ax.axhline(((len(r) - 2) + (len(r) - 3)) / 2 * 1.35, color="#999", lw=1.2, ls=":")
        ax.annotate(f"N = {len(d_):,}, Events = {int(d_.event.sum())}\nHeld-out C-index: with marker {d_.attrs['cv'][0]:.3f}, clinical only {d_.attrs['cv'][1]:.3f}", (0.5, 0.0), xycoords="axes fraction", xytext=(0, -50), textcoords="offset points", ha="center", va="top", fontsize=12, color=MUT)
    fig.legend(handles=[Patch(color=RED, label="p < 0.001"), Patch(color=ORG, label="p < 0.05"), Patch(color=GRY, label="Not significant")], loc="lower center", bbox_to_anchor=(0.475, 1.55 / (nrow * H1 + 3.6)), ncol=3, fontsize=11.5, frameon=False)
    note = (f"Cox models for {ENDP}. Panel A: all patients ({COHTXT}, no treatment term). Other panels: the same model fitted inside one treatment group only. TTV = log10 total tumour volume ({TTVU}); it is the primary biomarker and is always entered. "
            + ("One score = TTV (log10) and morphology beyond TTV (morphology score minus the part explained by log10 TTV, inside the group shown), combined by the linear predictor of a Cox model containing only these two (weights estimated out-of-fold, 5-fold, inside the group; clinical variables not used), standardised, per 1 SD. " if combined == "orth" else "")
            + ("3D score = ONE combined marker: TTV (log10) and the morphology features were entered together into an out-of-fold penalised Cox model stratified by treatment cohort (clinical variables not used); the standardised score is entered per 1 SD, with the same clinical variables, in every panel. " if combined is True else "")
            + ("Morphology beyond TTV = the 3D morphology score (built without TTV, out-of-fold, on all patients) minus the part explained by log10 TTV (linear regression residual inside the group shown), standardised, per 1 SD; it is uncorrelated with TTV, so it shows only what morphology adds beyond size. " if with_morph and not combined else "") + "Clinical variables are the same in every panel: " + (("those with univariable Cox p < " + str(a.p_uni) + " (each candidate tested alone, clinical data only, entered together; no further elimination), before any imaging marker was added. ") if (a.clin_select == "univariable" and not a.no_select) else ("those retained by bidirectional stepwise selection (enter likelihood-ratio p < " + str(a.p_in) + ", remove p > " + str(a.p_out) + ") using clinical data alone on all patients, before any imaging marker was added. ") if not a.no_select else "the prespecified set entered together. ")
            + (f"Candidate list excluded: {', '.join(_dc)}. " if _dc else "") + "C-index = held-out: 5-fold cross-validation repeated 5 times; each model (marker + clinical variables, or clinical variables only) is fitted on the training folds and applied to the held-out fold, on the same folds, inside the group shown. " + ("The univariable clinical screen was repeated inside every training fold (selection never saw the held-out fold); the hazard ratios in the panels use the set selected in all patients." if a.nested_select else "Clinical variable selection used all patients (not repeated inside folds).") + "")
    fig.text(0.5, 0.012, "\n".join(textwrap.fill(p, 200) for p in note.split("\n")), ha="center", va="bottom", fontsize=9.6, color=MUT)
    for e in ("png", "tiff", "pdf"): fig.savefig(os.path.join(a.out, f"{fname}.{e}"), dpi=300, facecolor="white")
    plt.close(fig)
if a.fig5_heldout:
    print("\n=== HELD-OUT C-INDEX OF THE FIVE FIGURE 5 MODELS (5-fold CV x5; out-of-fold predictions averaged over the 5 repeats; bootstrap CI over patients) ===")
    _t = []
    for n_ in COHS:
        _d = pd.read_excel(os.path.join(a.bio, f"biomarkers_{n_}{a.suffix}.xlsx")); _d["pid"] = _d["pid"].astype(str)
        _c = [c for c in _d.columns if re.search(r"(^|[_ ])tbr($|[_ ])|burden.?ratio", str(c), re.I)]
        if _c: _t.append(pd.DataFrame({"pid": _d["pid"], "cohort": n_, "tbr": pd.to_numeric(_d[_c[0]], errors="coerce")}))
    _d5 = df.copy()
    if _t: _d5 = _d5.merge(pd.concat(_t), on=["pid", "cohort"], how="left"); _d5["tbr_log10"] = np.log10(_d5["tbr"].clip(lower=0.01))
    else: print("  no TBR column found in the biomarker files: the TBR model is skipped")
    _CB5 = ["afp_log10", "age", "bclc"]; _M5 = [("Clinical (AFP, age, BCLC)", _CB5), ("Clinical + tumour size and count", _CB5 + ["size_cm", "count"])]
    if "tbr_log10" in _d5 and _d5["tbr_log10"].notna().all(): _M5.append(("Clinical + TBR", _CB5 + ["tbr_log10"]))
    elif "tbr_log10" in _d5: print(f"  TBR missing for {int(_d5['tbr_log10'].isna().sum())} patients: the TBR model is skipped (it must use the same patients)")
    _M5 += [("Clinical + TTV", _CB5 + ["ttv_log10"]), ("Clinical + TTV + size and count", _CB5 + ["ttv_log10", "size_cm", "count"])]
    def _oof(V, reps=5, folds=5):
        P = []
        for rp in range(reps):
            pr = np.zeros(len(_d5))
            for tr, te in StratifiedKFold(folds, shuffle=True, random_state=100 + rp).split(_d5, _d5["event"].values):
                mm = CoxPHFitter().fit(_d5.iloc[tr][V + ["duration", "event"]], "duration", "event"); pr[te] = mm.predict_log_partial_hazard(_d5.iloc[te][V]).values
            P.append(pr)
        return np.mean(P, axis=0)
    _T5, _E5 = _d5["duration"].values, _d5["event"].values; _PR5 = {nm_: _oof(V_) for nm_, V_ in _M5}
    _rng5 = np.random.default_rng(1); _BI5 = [_rng5.integers(0, len(_d5), len(_d5)) for _ in range(a.boot)]; _BC5 = {nm_: np.array([concordance_index(_T5[i], -p_[i], _E5[i]) for i in _BI5]) for nm_, p_ in _PR5.items()}
    _b5 = _M5[0][0]; _f5rows = []
    for nm_, _ in _M5:
        _c05 = concordance_index(_T5, -_PR5[nm_], _E5); _dl5 = _BC5[nm_] - _BC5[_b5]; _d05 = _c05 - concordance_index(_T5, -_PR5[_b5], _E5)
        _f5rows.append(dict(model=nm_, n=len(_d5), events=int(_E5.sum()), heldout_C=_c05, lo=np.percentile(_BC5[nm_], 2.5), hi=np.percentile(_BC5[nm_], 97.5), delta_vs_clinical=_d05 if nm_ != _b5 else np.nan, delta_lo=np.percentile(_dl5, 2.5) if nm_ != _b5 else np.nan, delta_hi=np.percentile(_dl5, 97.5) if nm_ != _b5 else np.nan))
    _R5 = pd.DataFrame(_f5rows); _R5.round(4).to_csv(os.path.join(a.out, "fig5_heldout_cindex.csv"), index=False); print(_R5.round(3).to_string(index=False))

draw_four_ttv()
draw_four_ttv("Fig_ttv_morphology_beyond_ttv_by_treatment", with_morph=True)
draw_four_ttv("Fig_combined_3d_score_clinical_by_treatment", combined=True)
draw_four_ttv("Fig_one_row_ttv_plus_morphology_beyond_ttv_by_treatment", combined="orth")

if a.freeze:   # ---- FINAL INTERNAL MODEL, saved for external validation (everything fitted on all internal patients; nothing is refitted externally)
    _w = W["m_" + MM]; _w = _w[_w != 0]; _cols = list(_w.index)
    _lp = df[_cols].values @ _w.values; _mu_m, _sd_m = float(_lp.mean()), float(_lp.std(ddof=1)); _mor = (_lp - _mu_m) / _sd_m
    _bb = np.polyfit(df["ttv_std"].values, _mor, 1); _rs = _mor - np.polyval(_bb, df["ttv_std"].values); _mu_r, _sd_r = float(_rs.mean()), float(_rs.std(ddof=1)); _orth = (_rs - _mu_r) / _sd_r
    _T = pd.DataFrame({"ttv_sd": df["ttv_sd"].values, "orth": _orth, "duration": df.duration.values, "event": df.event.values})
    _m2 = CoxPHFitter().fit(_T, "duration", "event"); _c2 = _m2.params_[["ttv_sd", "orth"]]; _l2 = _T[["ttv_sd", "orth"]].values @ _c2.values; _mu_t, _sd_t = float(_l2.mean()), float(_l2.std(ddof=1)); _tm = (_l2 - _mu_t) / _sd_t
    _FF = df[CLIN_A].copy(); _FF["tm_score"] = _tm; _FF["duration"] = df.duration.values; _FF["event"] = df.event.values
    _mf = CoxPHFitter().fit(_FF, "duration", "event"); _mc = CoxPHFitter().fit(df[CLIN_A + ["duration", "event"]], "duration", "event")
    _mf.baseline_survival_.to_csv(os.path.join(a.out, "frozen_baseline_survival_marker_plus_clinical.csv")); _mc.baseline_survival_.to_csv(os.path.join(a.out, "frozen_baseline_survival_clinical_only.csv"))
    FZ = dict(note="Final internal model, fitted on ALL internal patients; apply to external patients WITHOUT refitting. Internal patients: " + COHTXT, endpoint=ENDP, main_method=MM, ttv_unit=a.ttv_unit,
              ttv_log10=dict(TTVSTAT, formula="log10(total_tumor_volume_cc clipped at 0, plus 1)"), ttv_sd_definition=("ttv_std (standardised log10 TTV)" if a.ttv_unit == "sd" else "log10 TTV (not standardised)"),
              morphology=dict(features=_cols, weights=[float(x) for x in _w.values], feature_stats={c: FSTAT[c] for c in _cols}, lp_mean=_mu_m, lp_sd=_sd_m),
              residual_on_ttv_std=dict(slope=float(_bb[0]), intercept=float(_bb[1]), resid_mean=_mu_r, resid_sd=_sd_r),
              marker_cox=dict(coef_ttv_sd=float(_c2["ttv_sd"]), coef_morph_beyond_ttv=float(_c2["orth"]), lp_mean=_mu_t, lp_sd=_sd_t, internal_median_score=float(np.median(_tm))),
              clinical_variables=CLIN_A, clinical_units={"count": "per additional tumour", "afp_log10": "log10(AFP clipped at 0 + 1), per 10-fold", "age": "per year", "sex_male": "male = 1", "alb": "per 1 g/dL", "plat100": "PLAT / 100000", "inr_x10": "PTINR x 10", "hbsag": "positive = 1", "hcv": "positive = 1", "bclc": "stage", "bili_log10": "log10(BILI)", "size_cm": "cm"},
              coef_marker_plus_clinical={k: float(v) for k, v in _mf.params_.items()}, coef_clinical_only={k: float(v) for k, v in _mc.params_.items()},
              internal_in_sample=dict(n=len(df), events=int(df.event.sum()), marker_HR_per_SD=float(np.exp(_mf.params_["tm_score"])), C_marker_plus_clinical_apparent=float(_mf.concordance_index_), C_clinical_only_apparent=float(_mc.concordance_index_)))
    json.dump(FZ, open(os.path.join(a.out, "frozen_model.json"), "w"), indent=2)
    print(f"\nFROZEN MODEL saved: {os.path.join(a.out, 'frozen_model.json')} (morphology features {len(_cols)}, clinical {CLIN_A}; in-sample marker HR per SD {np.exp(_mf.params_['tm_score']):.2f}, apparent C {_mf.concordance_index_:.3f} vs clinical only {_mc.concordance_index_:.3f})")
draw(rS1, None, None, "A   Stepwise Cox over TTV, all individual 3D features and clinical variables", "", "Fig_solution1_stepwise_all", f"N = {len(df):,}, Events = {int(df.event.sum())}, C-index = {fits['S1'].concordance_index_:.2f} (apparent; selection not cross-validated)",
     f"Pooled Cox model for overall survival (OP + RFA + TACE, no treatment term). One bidirectional stepwise selection (enter likelihood-ratio p < {a.p_in}, remove Wald p > {a.p_out}) over {len(S1cands)} candidates: TTV (log10, per SD), "
     f"{len(FE)} individual 3D morphology features (log10 for size-type features, standardised, no score, no near-duplicate removal) and the {len(CLIN)} prespecified clinical variables. Imaging variables in bold. "
     + (_disc(S1_forced) + " " if S1_forced else "") + "Selection was done on all patients, so p-values and C-index are optimistic. " + units, bold=set(map(nice, ["ttv_sd"] + FE)))
draw(rP1, None, None, "A   Univariate screen, then stepwise Cox over TTV, morphology score and clinical variables", "", "Fig_protocol_stepwise_score", f"N = {len(df):,}, Events = {int(df.event.sum())}, C-index = {fits['P1'].concordance_index_:.2f} (apparent; selection not cross-validated)",
     f"Pooled Cox model for overall survival (OP + RFA + TACE, no treatment term). Every candidate (TTV, out-of-fold morphology score, 12 clinical variables) was first tested by univariate Cox regression; those with p < 0.05 entered one bidirectional stepwise selection "
     f"(enter likelihood-ratio p < {a.p_in}, remove Wald p > {a.p_out}). Imaging variables in bold. " + (_disc(P1_forced) + " " if P1_forced else "")
     + "Selection was done on all patients, so p-values and C-index are optimistic. " + units, bold={nice("ttv_sd"), nice("morph_sd")})
# TWO SEPARATE MODELS side by side: (A) TTV + clinical, (B) morphology score + clinical. The two markers are NOT in the same model.
def draw_two(rA, rB, fname):
    if a.minimal: return
    n = max(len(rA), len(rB)); H = max(10.2, 0.62 * n + 5.6); fig = plt.figure(figsize=(19, H), facecolor="white")
    gs = fig.add_gridspec(1, 2, width_ratios=[1, 1], wspace=1.5, left=0.17, right=0.86, top=1 - 0.8 / H, bottom=3.4 / H)
    for i, (r, ttl, k) in enumerate(((rA, "A   TTV + clinical variables", "B"), (rB, "B   Morphology score + clinical variables", "C"))):
        ax = fig.add_subplot(gs[0, i]); forest(ax, r, fs=14, tfs=12.5); ax.set_title(ttl, loc="left", fontsize=15, fontweight="bold", color=INK)
        ax.annotate(f"N = {len(df):,}, Events = {int(df.event.sum())}\nC-index = {fits[k].concordance_index_:.2f} (cross-validated {tab.set_index('model').loc[k, 'cv_C']:.2f})", (0.5, 0.0), xycoords="axes fraction", xytext=(0, -52), textcoords="offset points", ha="center", va="top", fontsize=12.5, color=MUT)
    fig.legend(handles=[Patch(color=RED, label="p < 0.001"), Patch(color=ORG, label="p < 0.05"), Patch(color=GRY, label="Not significant")], loc="lower center", bbox_to_anchor=(0.5, 1.95 / H), ncol=3, fontsize=11.5, frameon=False)
    fig.text(0.5, 0.012, "\n".join(textwrap.fill(p, 190) for p in (
        f"Two separate pooled Cox models for overall survival (OP + RFA + TACE, no treatment term); the two imaging markers are not in the same model. Panel A: TTV ({TTVU}) with the clinical variables. "
        f"Panel B: morphology score (per 1 SD) with the same clinical variables. The morphology score was built from {len(POOL)} of the {len(FE)} prespecified 3D features (near-duplicates removed, |r| > {a.r}, TTV not included) by an out-of-fold {NET if NET == 'LASSO' else NET.lower()} Cox model "
        f"stratified by treatment cohort (repeated {a.folds}-fold, penalty by inner cross-validation); clinical variables were not used to build it. " + clin_rule + units,)), ha="center", va="bottom", fontsize=9.6, color=MUT)
    for e in ("png", "tiff", "pdf"): fig.savefig(os.path.join(a.out, f"{fname}.{e}"), dpi=300, facecolor="white")
    plt.close(fig)
draw_two(rows["B"], rows["C"], "Fig_ttv_and_morphology_each_with_clinical")
# ONE figure: row 1 = TTV (own model with the clinical variables), row 2 = morphology score (own model with the same clinical variables), then the clinical variables (clinical-only baseline model)
_t = rows["B"].iloc[[0]].assign(variable=("TTV (per 10-fold increase)" if a.ttv_unit == "log10" else "TTV (per SD)") + "\n[model 1: TTV + clinical]"); _m = rows["C"].iloc[[0]].assign(variable="Morphology score (per SD)\n[model 2: morphology + clinical]")
_stack = pd.concat([_t, _m, rows["A"]], ignore_index=True); _cv = tab.set_index("model").cv_C
draw(_stack, None, None, "A   Imaging markers (each from its own model) and clinical variables", "", "Fig_ttv_morphology_rows_then_clinical",
     f"N = {len(df):,}, Events = {int(df.event.sum())}; C-index (cross-validated): clinical {_cv['A']:.2f}, clinical + TTV {_cv['B']:.2f}, clinical + morphology score {_cv['C']:.2f}",
     "Rows 1-2: hazard ratio of each imaging marker, each from its own pooled Cox model (OP + RFA + TACE, no treatment term) that also contains the clinical variables below; TTV and the morphology score are NOT in the same model. "
     f"Rows below the dotted line: clinical variables in the clinical-only baseline model (no imaging marker). TTV = {TTVU}; the morphology score is per 1 SD. The morphology score was built from {len(POOL)} of the {len(FE)} prespecified 3D features (near-duplicates removed, |r| > {a.r}, TTV not included) by an out-of-fold "
     f"{NET if NET == 'LASSO' else NET.lower()} Cox model stratified by treatment cohort; clinical variables were not used to build it. " + clin_rule + units, bold={_t.variable.iloc[0], _m.variable.iloc[0]}, divider=1)
# ONE figure (as requested): row 1 = marker 1 = TTV (own model with the clinical variables); row 2 = marker 2 = TTV + morphology combined = the 3D score (own model with the same clinical variables); then the clinical variables
_t2 = rows["B"].iloc[[0]].assign(variable=("Marker 1: TTV\n(per 10-fold increase)" if a.ttv_unit == "log10" else "Marker 1: TTV\n(per SD)"))
_c2 = rows["F1"].iloc[[0]].assign(variable="Marker 2: TTV + morphology\n(3D score, per SD)")
_stack2 = pd.concat([_t2, _c2, rows["A"]], ignore_index=True)
draw(_stack2, None, None, "A   Marker 1 (TTV), marker 2 (TTV + morphology, 3D score) and clinical variables", "", "Fig_ttv_then_3d_score_rows_then_clinical",
     f"N = {len(df):,}, Events = {int(df.event.sum())}; C-index (cross-validated): clinical {_cv['A']:.2f}, clinical + TTV {_cv['B']:.2f}, clinical + 3D score {_cv['D']:.2f}",
     "Rows 1-2: hazard ratio of each imaging marker, each from its own pooled Cox model (OP + RFA + TACE, no treatment term) that also contains the clinical variables below; the two markers are NOT in the same model. "
     f"Marker 1 = TTV ({TTVU}). Marker 2 = the combined 3D score (per 1 SD of the standardised score): TTV was put into the feature pool together with the morphology features (nothing forced), and the score was built by an out-of-fold "
     f"{NET if NET == 'LASSO' else NET.lower()} Cox model stratified by treatment cohort from {len(POOL)} of the {len(FE)} prespecified morphology features (near-duplicates removed, |r| > {a.r}) plus TTV; clinical variables were not used to build it. "
     "Rows below the dotted line: clinical variables in the clinical-only baseline model (no imaging marker). " + clin_rule + units, bold={_t2.variable.iloc[0], _c2.variable.iloc[0]}, divider=1)
# ONE model (as requested): TTV, morphology BEYOND TTV (morphology score with the part explained by TTV removed), then the clinical variables - all from the same Cox model.
# The model fits exactly like "TTV + morphology score + clinical"; only the parametrisation differs: TTV keeps the shared signal (it is the primary biomarker, fixed before the analysis), morphology is credited only with what TTV does not explain.
_b = np.polyfit(df["ttv_std"].values, df["morph_sd"].values, 1); _res = df["morph_sd"].values - np.polyval(_b, df["ttv_std"].values)
df["morph_orth"] = (_res - _res.mean()) / _res.std(); L["morph_orth"] = "Morphology beyond TTV\n(per SD)"
V3 = ["ttv_sd", "morph_orth"] + CLIN_A; m3, r3 = table(V3); fits["O1"] = m3; rows["O1"] = r3; _cvO = cv_c(V3)
print(f"\nONE model, TTV + morphology beyond TTV + clinical: TTV HR {r3.HR.iloc[0]:.2f} ({r3.lo.iloc[0]:.2f}-{r3.hi.iloc[0]:.2f}), p = {r3.p.iloc[0]:.2g}; morphology beyond TTV HR {r3.HR.iloc[1]:.2f} ({r3.lo.iloc[1]:.2f}-{r3.hi.iloc[1]:.2f}), p = {r3.p.iloc[1]:.2g}; "
      f"correlation of morphology-beyond-TTV with TTV = {np.corrcoef(df.morph_orth, df.ttv_std)[0, 1]:.2f}; cross-validated C = {_cvO:.3f}")
# ---- sensitivity: RIDGE-penalised final Cox on the same one-model variables (all inputs standardised; coefficients shrunken, so no valid CI / p)
_Z = df[V3].copy(); _Z = (_Z - _Z.mean()) / _Z.std(); _Z["duration"] = df.duration.values; _Z["event"] = df.event.values
_u = CoxPHFitter().fit(_Z, "duration", "event")
_rid = []
for _pen in (0.01, 0.03, 0.1, 0.3):
    _m = CoxPHFitter(penalizer=_pen, l1_ratio=0.0).fit(_Z, "duration", "event"); _prs = np.zeros(len(_Z))
    for _tr, _te in StratifiedKFold(5, shuffle=True, random_state=100).split(_Z, strat_lab(df)):
        _mm = CoxPHFitter(penalizer=_pen, l1_ratio=0.0).fit(_Z.iloc[_tr], "duration", "event"); _prs[_te] = _mm.predict_partial_hazard(_Z.iloc[_te][V3]).values
    _rid.append(dict(penalizer=_pen, HR_TTV_per_SD=np.exp(_m.params_["ttv_sd"]), HR_morph_beyond_TTV_per_SD=np.exp(_m.params_["morph_orth"]), cv_C=concordance_index(_Z.duration, -_prs, _Z.event)))
_rid.insert(0, dict(penalizer=0.0, HR_TTV_per_SD=np.exp(_u.params_["ttv_sd"]), HR_morph_beyond_TTV_per_SD=np.exp(_u.params_["morph_orth"]), cv_C=_cvO))
_rid = pd.DataFrame(_rid); _rid.to_csv(os.path.join(a.out, "one_model_ridge_penalised_final_cox.csv"), index=False)
print("\nRIDGE-penalised final Cox, same one-model variables (HRs per 1 SD, shrunken; penalizer 0 = ordinary Cox):\n" + _rid.round(3).to_string(index=False))
draw(r3, None, None, "A   One model: TTV, morphology beyond TTV, and clinical variables", "", "Fig_one_model_ttv_then_morphology_beyond_ttv",
     f"N = {len(df):,}, Events = {int(df.event.sum())}, C-index = {m3.concordance_index_:.2f} (cross-validated {_cvO:.2f})",
     f"One pooled Cox model for overall survival (OP + RFA + TACE, no treatment term); all rows come from the same model. TTV ({TTVU}) is entered first as the primary biomarker. "
     f"'Morphology beyond TTV' is the morphology score (built without TTV from {len(POOL)} of the {len(FE)} prespecified 3D features, near-duplicates removed, |r| > {a.r}, out-of-fold {NET if NET == 'LASSO' else NET.lower()} Cox model) "
     "after removing the part explained by TTV (linear regression residual, standardised, per 1 SD); it is therefore uncorrelated with TTV and shows only what morphology adds beyond TTV. "
     "The model fits identically to a model containing TTV and the unadjusted morphology score; only the credit given to the shared signal differs. " + clin_rule + units, bold={nice("ttv_sd"), nice("morph_orth")}, divider=1)
# methods figure
def draw_methods(MC):
    if a.minimal: return
    A_ = MC[MC.setting == "combined"].reset_index(drop=True); B_ = MC[MC.setting == "separate"].reset_index(drop=True)
    SN = {"enet": "Elastic-net" + (" (main)" if MM == "enet" else ""), "lasso": "LASSO", "ridge": "Ridge" + (" (main)" if MM == "ridge" else ""), "univ": "Univariate screen + Cox", "rsf": "Random survival forest", "enet_forced": f"{NET}, TTV forced",
          "full_enet": "Elastic-net, TTV + all features", "full_lasso": "LASSO, TTV + all features", "full_ridge": "Ridge, TTV + all features"}
    ra = pd.DataFrame({"variable": A_.method.map(SN), "HR": A_.HR, "lo": A_.lo, "hi": A_.hi, "p": A_.p}); rb = pd.DataFrame({"variable": (B_.method.map(SN) + " – " + B_.marker.str.split(" ").str[0]), "HR": B_.HR, "lo": B_.lo, "hi": B_.hi, "p": B_.p})
    H = max(7.5, 0.62 * max(len(ra), len(rb)) + 4.0); fig = plt.figure(figsize=(19, H), facecolor="white")
    gs = fig.add_gridspec(1, 2, width_ratios=[1, 1], wspace=1.5, left=0.17, right=0.86, top=1 - 0.9 / H, bottom=2.0 / H)
    ax = fig.add_subplot(gs[0, 0]); forest(ax, ra, fs=12, tfs=12); ax.set_title("A   Combined 3D score (TTV in the pool), per SD,\nadjusted for the clinical baseline", loc="left", fontsize=14, fontweight="bold")
    bx = fig.add_subplot(gs[0, 1]); forest(bx, rb, fs=12, tfs=12); bx.set_title("B   TTV and morphology score together in one model,\nper SD, adjusted for the clinical baseline", loc="left", fontsize=14, fontweight="bold")
    fig.text(0.5, 0.012, textwrap.fill("Same pool, same cross-validation folds, same clinical baseline (stepwise on clinical data alone); pooled Cox, no treatment term. " + NET + " Cox is the main method (named before the run); the others are sensitivity analyses. "
                                       "Random survival forest is not stratified by cohort. In panel B the two markers overlap strongly, so one can absorb the other.", 200), ha="center", va="bottom", fontsize=10, color=MUT)
    for e in ("png", "pdf"): fig.savefig(os.path.join(a.out, f"Fig_methods_comparison.{e}"), dpi=300, facecolor="white")
    plt.close(fig)
draw_methods(MC)

# ---------------------------------------------------------------- summary against the main goal
print("\n" + "=" * 100 + "\nSUMMARY FOR THE MAIN GOAL: are the 3D image markers independent predictors after adjusting for the clinical baseline? (pooled, no treatment term)\n" + "=" * 100)
print(f"Clinical baseline: {[flat(nice(c)) for c in CLIN_A]}")
print(f"S1 (one stepwise over TTV + {len(FE)} features + clinical): imaging variables in the final model: {img_S1 if img_S1 else 'none'}" + ("  [TTV removed automatically by the rule]" if S1_ttv_added else ""))
print(f"S6 (stepwise: univariate -> stepwise over TTV, morphology score, clinical): final model = {[flat(nice(c)) for c in P1]}" + (f"  [removed automatically by the rule: {[flat(nice(c)) for c in P1_add]}; see removed_imaging_variables_if_forced_in.csv]" if P1_add else ""))
for _, x in MC[MC.setting == "combined"].iterrows(): print(f"S2 combined 3D score, {x.method_name}: HR {x.HR:.2f} ({x.lo:.2f}-{x.hi:.2f}) per SD, p = {x.p:.3g}; LR p vs clinical = {x.LR_p_vs_clinical:.3g}")
for _, x in MC[MC.setting == "separate"].iterrows(): print(f"S3 separate markers, {x.method_name}: {x.marker}: HR {x.HR:.2f} ({x.lo:.2f}-{x.hi:.2f}), p = {x.p:.3g}; both markers together vs clinical LR p = {x.LR_p_vs_clinical:.3g}")
print("Per treatment group and treatment-adjusted results: extra/per_cohort.csv, extra/treatment_adjusted.csv")
print("\nSaved to", a.out)
