"""TTV, TBR and NTV from segmentation masks (the definitions used in the paper).

TTV (cc)  = tumor voxels x pixel_spacing_mm^2 x slice_thickness_mm / 1000
Liver (cc) = liver voxels x pixel_spacing_mm^2 x slice_thickness_mm / 1000
TBR (%)   = TTV / total liver volume x 100
NTV (cc)  = total liver volume - TTV (not below 0)

Masks are 3D arrays (slices, H, W), 0/1. Pixel spacing must be the effective spacing
of the mask grid (if a 512 x 512 slice was resized to 256 x 256, spacing is multiplied by 512/256).

Table mode: for a patient table with columns pid, total_tumor_volume_cc, liver_volume_cc,
adds tumor_burden_ratio (TBR, %) and ntv_cc.
  python biomarkers.py --table patients.xlsx --out patients_with_biomarkers.xlsx
"""
import argparse
import numpy as np
import pandas as pd


def volume_cc(mask, pixel_spacing_mm, slice_thickness_mm):
    return float((np.asarray(mask) > 0).sum()) * pixel_spacing_mm ** 2 * slice_thickness_mm / 1000.0


def compute_biomarkers(tumor_mask, liver_mask, pixel_spacing_mm, slice_thickness_mm):
    ttv = volume_cc(tumor_mask, pixel_spacing_mm, slice_thickness_mm)
    liver = volume_cc(liver_mask, pixel_spacing_mm, slice_thickness_mm)
    tbr = ttv / liver * 100.0 if liver > 0 else float("nan")
    ntv = max(liver - ttv, 0.0)
    return {"TTV_cc": ttv, "total_liver_volume_cc": liver, "TBR_percent": tbr, "NTV_cc": ntv}


def add_biomarker_columns(df, tumor_col="total_tumor_volume_cc", liver_col="liver_volume_cc"):
    df = df.copy()
    df["tumor_burden_ratio"] = df[tumor_col] / df[liver_col] * 100.0
    df["ntv_cc"] = (df[liver_col] - df[tumor_col]).clip(lower=0).round(1)
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", required=True, help="Excel with total_tumor_volume_cc and liver_volume_cc")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    add_biomarker_columns(pd.read_excel(a.table)).to_excel(a.out, index=False)
    print("Wrote", a.out)
