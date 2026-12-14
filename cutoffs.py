"""Youden-optimal cutoffs for TTV, TBR and NTV (per treatment cohort) and Kaplan-Meier / log-rank.

Cutoffs maximize Youden's J (sensitivity + specificity - 1) against a binary outcome (default: recurrence).
Direction: TTV and TBR higher = worse; NTV lower = worse.

  python cutoffs.py --bio-dir DIR --cohorts OP,RFA,TACE --outcome Recur
  (optional KM) add --time "Overall survival" --event Death --km-out DIR_OUT
Expected files: DIR/biomarkers_<COHORT><suffix>.xlsx with total_tumor_volume_cc, tumor_burden_ratio, ntv_cc.
"""
import argparse, os
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

BIOMARKERS = {"total_tumor_volume_cc": "higher_is_worse",
              "tumor_burden_ratio": "higher_is_worse",
              "ntv_cc": "lower_is_worse"}


def youden_cutoff(values, outcome, direction="higher_is_worse"):
    ok = values.notna() & outcome.notna()
    v, y = values[ok].values.astype(float), outcome[ok].values.astype(int)
    if direction == "higher_is_worse":
        fpr, tpr, thr = roc_curve(y, v)
    else:
        fpr, tpr, thr = roc_curve(y, -v)
        thr = -thr
    j = tpr - fpr
    k = int(np.argmax(j))
    return float(thr[k]), float(j[k]), int(ok.sum())


def km_logrank(df, col, cutoff, direction, time_col, event_col, ax=None, title=""):
    from lifelines import KaplanMeierFitter
    from lifelines.statistics import logrank_test
    d = df[[col, time_col, event_col]].dropna()
    d = d[d[time_col] > 0]
    worse = d[col] >= cutoff if direction == "higher_is_worse" else d[col] <= cutoff
    p = logrank_test(d[time_col][worse], d[time_col][~worse], d[event_col][worse], d[event_col][~worse]).p_value
    if ax is not None:
        for flag, lab in ((False, "better"), (True, "worse")):
            s = d[worse == flag]
            if len(s):
                KaplanMeierFitter().fit(s[time_col], s[event_col], label=f"{lab} (n={len(s)})").plot_survival_function(ax=ax)
        ax.set_title(f"{title}  log-rank p = {p:.3g}")
        ax.set_xlabel("Time (months)"); ax.set_ylabel("Survival probability")
    return p, int(worse.sum()), int((~worse).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bio-dir", required=True)
    ap.add_argument("--cohorts", default="OP,RFA,TACE")
    ap.add_argument("--suffix", default="")
    ap.add_argument("--outcome", default="Recur", help="binary column used for the Youden cutoff")
    ap.add_argument("--time", default="", help="time column for the optional Kaplan-Meier")
    ap.add_argument("--event", default="", help="event column for the optional Kaplan-Meier")
    ap.add_argument("--km-out", default="")
    a = ap.parse_args()
    rows = []
    for coh in [c.strip() for c in a.cohorts.split(",") if c.strip()]:
        df = pd.read_excel(os.path.join(a.bio_dir, f"biomarkers_{coh}{a.suffix}.xlsx"))
        if a.outcome not in df.columns:
            print(f"{coh}: outcome column '{a.outcome}' not found"); continue
        for col, direction in BIOMARKERS.items():
            if col not in df.columns:
                continue
            cut, j, n = youden_cutoff(df[col], df[a.outcome], direction)
            r = dict(cohort=coh, biomarker=col, cutoff=cut, youden_J=j, n=n)
            if a.time and a.event and a.time in df.columns and a.event in df.columns:
                p, nw, nb = km_logrank(df, col, cut, direction, a.time, a.event)
                r.update(logrank_p=p, n_worse=nw, n_better=nb)
            rows.append(r)
            print(f"{coh:6s} {col:24s} cutoff={cut:.2f}  J={j:.3f}  n={n}")
    if a.km_out:
        os.makedirs(a.km_out, exist_ok=True)
        pd.DataFrame(rows).to_csv(os.path.join(a.km_out, "youden_cutoffs.csv"), index=False)


if __name__ == "__main__":
    main()
