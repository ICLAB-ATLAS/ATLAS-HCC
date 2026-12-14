"""Per-patient survival risk from the FROZEN ATLAS model (imaging marker + clinical), with a Youden high/low cutoff.

Steps: (1) score every patient with the frozen model (nothing refitted); (2) on the INTERNAL cohorts only: baseline survival (Breslow) and the Youden cutoff
at --horizon months; (3) apply the same baseline and cutoff, unchanged, to internal and external cohorts; (4) Kaplan-Meier high vs low and a calibration plot.
Risk score = frozen linear predictor of marker + clinical (higher = higher risk). Survival probability S(t) = exp(-H0(t) * exp(lp - mean internal lp)).
"""
import argparse, json, os, re, sys, warnings
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from lifelines import KaplanMeierFitter
from lifelines.statistics import logrank_test
from lifelines.utils import concordance_index
from sklearn.metrics import roc_curve
warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True); ap.add_argument("--features", required=True); ap.add_argument("--bio", required=True)
ap.add_argument("--internal", default="OP,RFA,TACE"); ap.add_argument("--external", default="HK,Taichung")
ap.add_argument("--suffix", default=""); ap.add_argument("--colmap", default="")
ap.add_argument("--horizon", type=float, default=36, help="months used for the Youden cutoff and the calibration plot")
ap.add_argument("--oof", default="", help="patient_oof_marker_pooled.csv written by survival_analysis.py (out-of-fold marker); enables the internal HELD-OUT validation of the risk output")
ap.add_argument("--out", required=True)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
M = json.load(open(a.model)); DEF = dict(time="Overall survival", event="Death", afp="AFP", age="Age", count="Tumor number", sex="Sex", alb="ALB", plat="PLAT", inr="PTINR", hbs="HBsAg", hcv="HCV")
CM = json.load(open(a.colmap)) if a.colmap else {}
nc = lambda d: d.rename(columns=lambda c: re.sub(r"\s+", " ", str(c).replace("\n", " ")).strip())
F = pd.read_csv(a.features, dtype={"pid": str}); mo, rs, mc, CLIN = M["morphology"], M["residual_on_ttv_std"], M["marker_cox"], M["clinical_variables"]; cols = mo["features"]; w = np.array(mo["weights"])
miss = [c for c in cols if c not in F.columns]
if miss: sys.exit(f"features file lacks: {miss}")
def score(coh):
    cm = dict(DEF, **CM.get(coh, {})); d = nc(pd.read_excel(os.path.join(a.bio, f"biomarkers_{coh}{a.suffix}.xlsx"))); d["pid"] = d["pid"].astype(str); num = lambda k: pd.to_numeric(d[cm[k]], errors="coerce") if cm[k] in d.columns else pd.Series(np.nan, index=d.index)
    t = pd.DataFrame({"pid": d["pid"], "cohort": coh, "duration": num("time"), "event": num("event"), "ttv": pd.to_numeric(d["total_tumor_volume_cc"], errors="coerce"), "count": num("count"),
                      "afp_log10": np.log10(num("afp").clip(lower=0) + 1), "age": num("age"), "sex_male": (num("sex") == 1).astype(float).where(num("sex").notna()), "alb": num("alb"),
                      "plat100": num("plat") / 100000.0, "inr_x10": num("inr") * 10.0, "hbsag": num("hbs"), "hcv": num("hcv")})
    t = t.merge(F[["pid"] + cols], on="pid", how="left"); t = t[t.duration > 0]; X = np.zeros((len(t), len(cols)))
    for j, c in enumerate(cols):
        st = mo["feature_stats"][c]; v = pd.to_numeric(t[c], errors="coerce")
        if st["log"]: v = np.log10(v.clip(lower=st["minpos"])) if st["pos"] else np.log10(v.clip(lower=0) + 1)
        X[:, j] = ((v - st["mean"]) / st["sd"]).fillna(0.0).values
    morph = (X @ w - mo["lp_mean"]) / mo["lp_sd"]; tl = np.log10(t.ttv.clip(lower=0) + 1); ts = (tl - M["ttv_log10"]["mean"]) / M["ttv_log10"]["sd"]; tsd = ts if M["ttv_unit"] == "sd" else tl
    orth = (morph - (rs["slope"] * ts.values + rs["intercept"]) - rs["resid_mean"]) / rs["resid_sd"]
    t["tm_score"] = (mc["coef_ttv_sd"] * tsd.values + mc["coef_morph_beyond_ttv"] * orth - mc["lp_mean"]) / mc["lp_sd"]
    t = t[t[["duration", "event", "ttv", "tm_score"] + CLIN].notna().all(axis=1)].reset_index(drop=True); cf = M["coef_marker_plus_clinical"]
    t["lp"] = sum(cf[k] * t[k] if k != "tm_score" else cf[k] * t["tm_score"] for k in cf); return t
split = lambda s: [c.strip() for c in s.split(",") if c.strip()]
INT = pd.concat([score(c) for c in split(a.internal)], ignore_index=True); EXT = [score(c) for c in split(a.external) if os.path.exists(os.path.join(a.bio, f"biomarkers_{c}{a.suffix}.xlsx"))]
# baseline cumulative hazard (Breslow) from the internal cohorts, using the frozen lp
lp0 = INT.lp.mean(); ev = np.sort(INT.duration[INT.event == 1].unique()); T, E, R = INT.duration.values, INT.event.values, np.exp(INT.lp.values - lp0)
H0 = np.cumsum([((T == u) & (E == 1)).sum() / R[T >= u].sum() for u in ev])
def H(t): i = np.searchsorted(ev, t, side="right") - 1; return 0.0 if i < 0 else H0[i]
# Youden cutoff at the horizon (patients censored before the horizon are left out)
h = a.horizon; use = (INT.event == 1) & (INT.duration <= h) | (INT.duration >= h); y = ((INT.event == 1) & (INT.duration <= h))[use].astype(int)
fpr, tpr, thr = roc_curve(y, INT.lp[use]); cut = float(thr[np.argmax(tpr - fpr)])
print(f"Youden cutoff on the risk score at {h:g} months (internal, n={int(use.sum())}): {cut:.3f}  (sensitivity {tpr[np.argmax(tpr-fpr)]:.2f}, specificity {1-fpr[np.argmax(tpr-fpr)]:.2f})")
pd.DataFrame({"time_months": ev, "baseline_cumulative_hazard": H0}).to_csv(os.path.join(a.out, "baseline_cumulative_hazard.csv"), index=False)   # needed by the hospital software: S(t) = exp(-H0(t) * exp(risk_score - internal_mean_lp))
json.dump(dict(horizon_months=h, youden_cutoff_risk_score=cut, internal_mean_lp=float(lp0), cohorts_for_cutoff=split(a.internal)), open(os.path.join(a.out, "risk_cutoff_locked.json"), "w"), indent=1)
allp = []; sets = [("Internal (OP+RFA+TACE)", INT)] + [(c.cohort.iloc[0] + " (external)", c) for c in EXT]
fig, axs = plt.subplots(2, len(sets), figsize=(4.6 * len(sets), 8.4), squeeze=False)
for k, (name, t) in enumerate(sets):
    t = t.copy(); t["risk_group"] = np.where(t.lp > cut, "high", "low")
    for m in (12, 36, 60): t[f"death_risk_{m}m"] = 1 - np.exp(-H(m) * np.exp(t.lp - lp0))
    allp.append(t[["pid", "cohort", "duration", "event", "ttv"] + CLIN + ["tm_score", "lp", "risk_group", "death_risk_12m", "death_risk_36m", "death_risk_60m"]].rename(columns={"lp": "risk_score"}))
    hi = t.risk_group == "high"; p = logrank_test(t.duration[hi], t.duration[~hi], t.event[hi], t.event[~hi]).p_value if hi.any() and (~hi).any() else np.nan
    ax = axs[0, k]
    for g, col in (("low", "#2f6db5"), ("high", "#d9534f")):
        s = t[t.risk_group == g]
        if len(s): KaplanMeierFitter().fit(s.duration, s.event, label=f"{g} (n={len(s)})").plot_survival_function(ax=ax, color=col, ci_alpha=0.12)
    ax.set_title(f"{name}\nlog-rank p = {p:.3g}", fontsize=10); ax.set_xlabel("Time (months)"); ax.set_ylabel("Survival probability"); ax.set_ylim(0, 1.02)
    # calibration at the horizon: 4 risk groups, predicted vs observed (KM)
    ax = axs[1, k]; t["q"] = pd.qcut(t.lp.rank(method="first"), 4, labels=False); xs, ys = [], []
    for q in range(4):
        s = t[t.q == q]; xs.append((np.exp(-H(h) * np.exp(s.lp - lp0))).mean()); km = KaplanMeierFitter().fit(s.duration, s.event); ys.append(float(km.predict(h)))
    ax.plot([0, 1], [0, 1], "--", color="grey"); ax.plot(xs, ys, "o-", color="#1b8a8f"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_xlabel(f"Predicted {h:g}-month survival"); ax.set_ylabel("Observed (Kaplan-Meier)"); ax.set_title("Calibration, 4 risk groups", fontsize=10)
    print(f"{name}: N={len(t)}, events={int(t.event.sum())}, C-index of the risk score {concordance_index(t.duration, -t.lp, t.event):.3f}, high/low = {int(hi.sum())}/{int((~hi).sum())}, log-rank p = {p:.3g}")
plt.tight_layout(); fig.savefig(os.path.join(a.out, "Fig_risk_KM_and_calibration.png"), dpi=200)
pd.concat(allp).round(4).to_csv(os.path.join(a.out, "patient_risk_output.csv"), index=False); print("Wrote patient_risk_output.csv, risk_cutoff_locked.json, Fig_risk_KM_and_calibration.png in", a.out)

# ---------------- internal HELD-OUT validation of the risk output (5-fold x5; everything below is fitted on the training folds only) ----------------
if a.oof:
    from sklearn.model_selection import StratifiedKFold
    from lifelines import CoxPHFitter
    O = pd.read_csv(a.oof, dtype={"pid": str}); D = INT.drop(columns=["tm_score"]).merge(O, on=["pid", "cohort"], how="inner").reset_index(drop=True)
    print(f"\nINTERNAL HELD-OUT validation: {len(D)} patients with an out-of-fold marker ({len(INT) - len(D)} without)")
    CAND = CLIN + (["sex_male"] if "sex_male" not in CLIN and D["sex_male"].notna().all() else [])   # the screen also sees sex, which failed it in the full-data screen
    def fit_fold(dtr):
        sel = []
        for c in CAND:
            try:
                if CoxPHFitter().fit(dtr[[c, "duration", "event"]], "duration", "event").summary.loc[c, "p"] < 0.05: sel.append(c)
            except Exception: pass
        V = ["tm_score"] + sel; m = CoxPHFitter().fit(dtr[V + ["duration", "event"]], "duration", "event"); lp = dtr[V].values @ m.params_[V].values; lp0 = lp.mean()
        T_, E_, R_ = dtr.duration.values, dtr.event.values, np.exp(lp - lp0); ev_ = np.sort(np.unique(T_[E_ == 1])); H0_ = np.cumsum([((T_ == u) & (E_ == 1)).sum() / R_[T_ >= u].sum() for u in ev_])
        use_ = ((E_ == 1) & (T_ <= h)) | (T_ >= h); y_ = ((E_ == 1) & (T_ <= h))[use_].astype(int); f_, t_, th_ = roc_curve(y_, lp[use_]); cu = float(th_[np.argmax(t_ - f_)])
        return V, m.params_[V].values, lp0, ev_, H0_, cu
    Cs, Cc, first = [], [], None
    for rp in range(5):
        lpv = np.zeros(len(D)); S36 = np.zeros(len(D)); grp = np.zeros(len(D), dtype=bool); lpc = np.zeros(len(D))
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=100 + rp).split(D, D.event.values):
            dtr, dte = D.iloc[tr], D.iloc[te]; V, b, lp0_, ev_, H0_, cu = fit_fold(dtr); l = dte[V].values @ b - lp0_; lpv[te] = l   # centred on the training-fold mean, as in the main script's held-out C-index
            i = np.searchsorted(ev_, h, side="right") - 1; Hh = 0.0 if i < 0 else H0_[i]; S36[te] = np.exp(-Hh * np.exp(l)); grp[te] = (l + lp0_) > cu
            sel = [c for c in V if c != "tm_score"]
            _mc = CoxPHFitter().fit(dtr[sel + ["duration", "event"]], "duration", "event") if sel else None; lpc[te] = (dte[sel].values @ _mc.params_[sel].values - (dtr[sel].values @ _mc.params_[sel].values).mean()) if sel else 0.0
        Cs.append(concordance_index(D.duration, -lpv, D.event)); Cc.append(concordance_index(D.duration, -lpc, D.event))
        if first is None: first = (lpv.copy(), S36.copy(), grp.copy())
    lpv, S36, grp = first; D["risk_score_heldout"] = lpv; D[f"survival_prob_{h:g}m_heldout"] = S36; D["risk_group_heldout"] = np.where(grp, "high", "low")
    p = logrank_test(D.duration[grp], D.duration[~grp], D.event[grp], D.event[~grp]).p_value
    print(f"   held-out C-index of the risk score (marker + clinical, clinical screen and cutoff inside each fold): {np.mean(Cs):.3f}; clinical only {np.mean(Cc):.3f}; difference {np.mean(Cs) - np.mean(Cc):+.3f}")
    print(f"   held-out high/low = {int(grp.sum())}/{int((~grp).sum())}, log-rank p = {p:.3g}")
    D[["pid", "cohort", "duration", "event", "tm_score", "risk_score_heldout", f"survival_prob_{h:g}m_heldout", "risk_group_heldout"]].round(4).to_csv(os.path.join(a.out, "patient_risk_internal_heldout.csv"), index=False)
    fg, ax2 = plt.subplots(1, 2, figsize=(9.2, 4.2))
    for g, col in (("low", "#2f6db5"), ("high", "#d9534f")):
        s_ = D[D.risk_group_heldout == g]; KaplanMeierFitter().fit(s_.duration, s_.event, label=f"{g} (n={len(s_)})").plot_survival_function(ax=ax2[0], color=col, ci_alpha=0.12)
    ax2[0].set_title(f"Internal held-out risk groups\nlog-rank p = {p:.3g}", fontsize=10); ax2[0].set_xlabel("Time (months)"); ax2[0].set_ylabel("Survival probability"); ax2[0].set_ylim(0, 1.02)
    D["q"] = pd.qcut(D[f"survival_prob_{h:g}m_heldout"].rank(method="first"), 4, labels=False); px = [D[D.q == q][f"survival_prob_{h:g}m_heldout"].mean() for q in range(4)]; py = [float(KaplanMeierFitter().fit(D[D.q == q].duration, D[D.q == q].event).predict(h)) for q in range(4)]
    ax2[1].plot([0, 1], [0, 1], "--", color="grey"); ax2[1].plot(px, py, "o-", color="#1b8a8f"); ax2[1].set_xlim(0, 1); ax2[1].set_ylim(0, 1); ax2[1].set_xlabel(f"Predicted {h:g}-month survival (held-out)"); ax2[1].set_ylabel("Observed (Kaplan-Meier)"); ax2[1].set_title("Calibration, 4 groups", fontsize=10)
    plt.tight_layout(); fg.savefig(os.path.join(a.out, "Fig_risk_internal_heldout.png"), dpi=200); print("   wrote patient_risk_internal_heldout.csv and Fig_risk_internal_heldout.png")
