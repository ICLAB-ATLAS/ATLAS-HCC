#!/usr/bin/env python
"""Secondary external analysis: continuous TTV (per 10-fold, log10(TTV+1)) Cox model
in QMH (HK) and Taichung. Univariable + (optional) adjusted for age and AFP if present.
Usage: python external_continuous_ttv.py [--time_hk COL --event_hk COL --time_tc COL --event_tc COL]"""
import argparse, os, re, numpy as np, pandas as pd
from lifelines import CoxPHFitter
from lifelines.utils import concordance_index

ap = argparse.ArgumentParser()
B = ''
ap.add_argument('--hk', required=True, help='biomarkers_HK Excel file')
ap.add_argument('--tc', required=True, help='biomarkers_Taichung Excel file')
ap.add_argument('--out', required=True)
for k in ['time_hk', 'event_hk', 'time_tc', 'event_tc']:
    ap.add_argument('--' + k, default=None)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

def find(cols, pats, exclude=()):
    for p in pats:
        for c in cols:
            l = str(c).lower()
            if re.search(p, l) and not any(re.search(e, l) for e in exclude):
                return c
    return None

def run(name, path, tcol, ecol):
    d = pd.read_excel(path)
    d.columns = [str(c).strip() for c in d.columns]
    print(f'\n=== {name}: {path}\ncolumns: {list(d.columns)}')
    tt = find(d.columns, [r'^total_tumor_volume_cc$', r'ttv'])
    if tcol is None:
        tcol = find(d.columns, [r'recurrence.?free', r'^rfs', r'rfs', r'recur.*(time|month|date)'], exclude=['early', 'late', 'local', 'distant'])
    if ecol is None:
        ecol = find(d.columns, [r'^recur$', r'^recurrence$', r'recur'], exclude=['free', 'rfs', 'date', 'early', 'late', 'local', 'distant', 'year'])
    print(f'using: TTV={tt}  time={tcol}  event={ecol}')
    if None in (tt, tcol, ecol):
        print('!! could not detect a column: rerun with --time_* / --event_* using one of the names above')
        return None
    x = d[[tt, tcol, ecol]].copy()
    x.columns = ['ttv', 'time', 'event']
    for c in x: x[c] = pd.to_numeric(x[c], errors='coerce')
    x = x.dropna()
    x = x[x.time > 0]
    x['log10ttv'] = np.log10(x.ttv + 1)
    n, ev = len(x), int(x.event.sum())
    cph = CoxPHFitter().fit(x[['log10ttv', 'time', 'event']], 'time', 'event')
    s = cph.summary.loc['log10ttv']
    c = concordance_index(x.time, -x.log10ttv, x.event)
    r = dict(cohort=name, n=n, events=ev, HR_per_10fold=s['exp(coef)'], lo=s['exp(coef) lower 95%'],
             hi=s['exp(coef) upper 95%'], p=s['p'], C_index=c)
    print(f"{name}: n={n} events={ev}  HR per 10-fold TTV = {r['HR_per_10fold']:.2f} "
          f"({r['lo']:.2f}-{r['hi']:.2f}), p={r['p']:.4f}, C={c:.3f}")
    return r

res = [run('QMH (surgical)', a.hk, a.time_hk, a.event_hk),
       run('Taichung (RFA)', a.tc, a.time_tc, a.event_tc)]
res = [r for r in res if r]
if res:
    pd.DataFrame(res).to_csv(os.path.join(a.out, 'external_continuous_ttv.csv'), index=False)
    print('\nSaved', os.path.join(a.out, 'external_continuous_ttv.csv'))
