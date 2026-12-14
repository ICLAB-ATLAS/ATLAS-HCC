"""Segmentation and detection evaluation (Dice, recall, precision, IoU; slice, patient and global level; by tumor size; detection rate).

Inputs: two folders with one 3D array per patient, same file name in both, shape [slices, H, W], values 0/1
  --pred_dir  predicted tumor masks (e.g. tumor_mask.npy collected per patient, after post-processing)
  --gt_dir    reference tumor masks
  --size_csv     optional csv/xlsx with columns pid, tumor_size_cm (tumor size measured by the clinicians); gives the size categories
  --group_csv    optional csv with columns pid, group (e.g. OP, RFA, TACE); results are also given per group

  python evaluate_segmentation.py --pred_dir PRED --gt_dir GT --size_csv sizes.csv --out_dir results

Definitions
  slice level    metrics per slice, averaged over slices that contain reference tumor
  patient level  metrics over the whole 3D volume of one patient, averaged over patients
  Global Dice    all tumor pixels of all patients pooled before computing overlap
  size category  clinician-measured tumor size (tumor_size_cm): <2, 2-3, 3-5, >5 cm
  lesion count   single vs multiple 3D connected components of the reference mask
  detection      a patient is detected when the prediction overlaps the reference tumor on at least one tumor-positive slice;
                 sensitivity with Wilson 95% CI
"""
import argparse, math, os
import numpy as np
import pandas as pd
from scipy.ndimage import label

CATS = ["<2cm", "2-3cm", "3-5cm", ">5cm"]


def counts(p, g):
    p, g = p > 0, g > 0
    return int((p & g).sum()), int((p & ~g).sum()), int((~p & g).sum())      # TP, FP, FN


def metrics(tp, fp, fn, eps=1e-8):
    return dict(dice=2 * tp / (2 * tp + fp + fn + eps), recall=tp / (tp + fn + eps),
                precision=tp / (tp + fp + eps), iou=tp / (tp + fp + fn + eps))


def size_category(d):
    if d is None or d != d:
        return None
    return "<2cm" if d < 2 else "2-3cm" if d < 3 else "3-5cm" if d < 5 else ">5cm"


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n; den = 1 + z ** 2 / n; c = (p + z ** 2 / (2 * n)) / den
    h = z * math.sqrt((p * (1 - p) + z ** 2 / (4 * n)) / n) / den
    return max(0.0, c - h), min(1.0, c + h)


def evaluate_patient(pred, gt, size_cm):
    tp, fp, fn = counts(pred, gt)
    r = dict(TP=tp, FP=fp, FN=fn, **{f"patient_{k}": v for k, v in metrics(tp, fp, fn).items()})
    has = np.where((gt > 0).reshape(len(gt), -1).any(axis=1))[0]
    sl = [metrics(*counts(pred[i], gt[i])) for i in has]
    for k in ("dice", "recall", "precision", "iou"):
        r[f"slice_{k}"] = float(np.mean([m[k] for m in sl])) if sl else float("nan")
    r["detected"] = bool(len(has) and any(((pred[i] > 0) & (gt[i] > 0)).any() for i in has)) if len(has) else None
    r["n_lesions"] = int(label(gt > 0, structure=np.ones((3, 3, 3)))[1])
    r["size_category"] = size_category(size_cm)
    return r


def summarize(df, name):
    rows = []
    for label_, d in [("All", df)] + [(f"size {c}", df[df.size_category == c]) for c in CATS] + \
                     [("single lesion", df[df.n_lesions == 1]), ("multiple lesions", df[df.n_lesions > 1])]:
        if not len(d):
            continue
        tp, fp, fn = d.TP.sum(), d.FP.sum(), d.FN.sum(); g = metrics(tp, fp, fn)
        ev = d[d.detected.notna()]; k, n = int(ev.detected.sum()), len(ev); lo, hi = wilson(k, n)
        rows.append(dict(group=name, subset=label_, n_patients=len(d),
                         global_dice=g["dice"], patient_dice=d.patient_dice.mean(), patient_recall=d.patient_recall.mean(),
                         patient_precision=d.patient_precision.mean(), patient_iou=d.patient_iou.mean(),
                         slice_dice=d.slice_dice.mean(), slice_recall=d.slice_recall.mean(),
                         slice_precision=d.slice_precision.mean(), slice_iou=d.slice_iou.mean(),
                         detected=k, evaluable=n, sensitivity=(k / n if n else float("nan")), ci_low=lo, ci_high=hi))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred_dir", required=True); ap.add_argument("--gt_dir", required=True)
    ap.add_argument("--size_csv", default=""); ap.add_argument("--group_csv", default="")
    ap.add_argument("--out_dir", required=True)
    a = ap.parse_args(); os.makedirs(a.out_dir, exist_ok=True)
    rd = lambda p: pd.read_excel(p, dtype={"pid": str}) if p.endswith((".xlsx", ".xls")) else pd.read_csv(p, dtype={"pid": str})
    sp = pd.to_numeric(rd(a.size_csv).set_index("pid").tumor_size_cm, errors="coerce").to_dict() if a.size_csv else {}
    recs = []
    for f in sorted(os.listdir(a.gt_dir)):
        if not f.endswith(".npy") or not os.path.exists(os.path.join(a.pred_dir, f)):
            continue
        pid = f[:-4]
        gt = np.load(os.path.join(a.gt_dir, f)); pr = np.load(os.path.join(a.pred_dir, f))
        recs.append(dict(pid=pid, **evaluate_patient(pr, gt, sp.get(pid))))
    df = pd.DataFrame(recs)
    if a.group_csv:
        df = df.merge(pd.read_csv(a.group_csv, dtype={"pid": str}), on="pid", how="left")
    df.to_csv(os.path.join(a.out_dir, "per_patient_results.csv"), index=False)
    rows = summarize(df, "all patients")
    if "group" in df.columns:
        for g, d in df.groupby("group"):
            rows += summarize(d, str(g))
    out = pd.DataFrame(rows); out.round(4).to_csv(os.path.join(a.out_dir, "summary_results.csv"), index=False)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
