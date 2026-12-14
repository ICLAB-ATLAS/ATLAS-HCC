#!/usr/bin/env python3
"""
morphology_features.py -- 3D tumor shape features (35) from the predicted tumor masks.

Adapter around an external 3D morphology package (radiomicsutil/ and Extract_3D_features_batch.py;
not part of this repository). Steps, as in that package:
  1. per axial slice keep the largest contour; slices without tumor are dropped
  2. simulate_masks(): one-point mask added above and below the tumor to close the mesh
  3. nearest-neighbour interpolation between slices onto a grid with z step = slice thickness
  4. ThreedMorphologyFeaturesExtractor(vol, x, y, z).all(...) -> 35 features
     (marching cubes, largest connected component, Open3D Laplacian smoothing, convex hull, PCA axes, curvature)

Differences from the package's own script: the real pixel spacing of each patient is used, and the grid is 256 x 256.
Features are prefixed  morph_ . Zero-variance columns are dropped automatically in the survival step.

Needs the package folder (--morph_dir) and, in the Python environment: open3d, trimesh, opencv, scikit-learn,
scikit-image, PyWavelets, largestinteriorrectangle, ipython (package README: Python 3.8-3.10, open3d==0.17).

Usage:
  python morphology_features.py --morph_dir /path/to/package --base OUT_DIR \
      --mask_template "MASKS/{cohort}/{pid}.npy" --spacing_csv spacing.csv --native_matrix 512 --jobs 8
Output: <base>/morph_features_per_patient.csv   (resumable)
"""
import argparse, os, sys, importlib.util, warnings
import numpy as np, pandas as pd, cv2
from scipy import interpolate

warnings.filterwarnings("ignore")


def load_package(morph_dir, as_is=False):
    sys.path.insert(0, os.path.abspath(morph_dir))
    os.environ.setdefault("QT_API", "pyqt5")
    spec = importlib.util.spec_from_file_location("morph_batch", os.path.join(morph_dir, "Extract_3D_features_batch.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)            # the package's module: defines simulate_masks (imports radiomicsutil)
    import radiomicsutil.threed as T
    from scipy.spatial.transform import Rotation

    class _SafeRotation:
        """The package code builds a Rotation from PCA axes; with newer scipy a reflected (det<0) axis set raises an error.
        Flip one axis sign first.  Only the orientation features (quaternion_*, euler_*) are affected; shape is not."""
        @staticmethod
        def from_matrix(m):
            m = np.asarray(m, float)
            if np.linalg.det(m) < 0:
                m = m.copy(); m[-1] *= -1
            return Rotation.from_matrix(m)
    T.R = _SafeRotation
    Base = T.ThreedMorphologyFeaturesExtractor

    class _Extractor(Base):
        """the package's volume fallback (used when Open3D says the mesh is not watertight) returns a VOXEL COUNT instead of mm^3,
        which then breaks solidity, equivalent diameter, sphericity, compactness... for those patients (units mixed
        between patients).  Fix = report voxel count x voxel volume (mm^3).  Nothing else is changed.
        Switch off with --as_is to get the package's numbers exactly."""
        def __init__(self, vol, x, y, z, *a, **k):
            self._vox_mm3 = float((x[1] - x[0]) ** 2 * (z[1] - z[0]))
            super().__init__(vol, x, y, z, *a, **k)

        @property
        def voi_voxels(self):
            return self._voi_voxels * self._vox_mm3
    return mod.simulate_masks, (Base if as_is else _Extractor)


def largest_contour_mask(s):
    """the package's getROIMask: largest external contour of the slice, filled (255)."""
    cs, _ = cv2.findContours((s > 0).astype(np.uint8) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs:
        return None
    big = max(cs, key=cv2.contourArea)
    m = np.zeros(s.shape, np.uint8)
    cv2.drawContours(m, [big], 0, 255, thickness=cv2.FILLED)
    return m


def morph_features(mask_zyx, pix, thick, simulate_masks, Extractor):
    H, W = mask_zyx.shape[1:]
    masks, locs = [], []
    for z in range(mask_zyx.shape[0]):
        if mask_zyx[z].any():
            m = largest_contour_mask(mask_zyx[z])
            if m is not None and m.any():
                masks.append(m)
                locs.append(float(z) * thick)
    if not masks:
        raise ValueError("no tumour")
    masks, locs = simulate_masks(masks, locs, thick)          # the package's function, unchanged
    z = np.array(locs)
    y = np.arange(H) * pix
    x = np.arange(W) * pix
    mb = np.array([(m > 0).astype(int) for m in masks])
    z_mask = np.arange(z.min(), z.max() + thick, thick)
    xm, ym, zm = np.meshgrid(x, y, z_mask, indexing="ij")
    it = interpolate.RegularGridInterpolator((x, y, z), np.moveaxis(mb, 0, -1), method="nearest",
                                             bounds_error=False, fill_value=0)
    vol = it((xm, ym, zm))
    import io, contextlib
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        df = Extractor(vol, x, y, z).all("p")                 # the package's extractor, unchanged
    out = {("morph_" + c[2:] if c.startswith("p_") else c): float(df[c].iloc[0]) for c in df.columns}
    # the package code falls back to a VOXEL COUNT (not mm^3) for volume when the mesh is not watertight -> flag it
    out["morph_volume_fallback"] = int("Use voxel to estimate volume" in buf.getvalue())
    return out


_PKG = {}


def run_one(args):
    cohort, pid, path, spi, a = args
    try:
        if "f" not in _PKG:
            _PKG["f"] = load_package(a.morph_dir, a.as_is)
        sim, Ext = _PKG["f"]
        m = np.squeeze(np.load(path))
        if m.ndim == 2:                 # single-slice tumour: np.squeeze removed the slice axis
            m = m[None]
        if m.ndim != 3:
            raise ValueError(f"mask ndim={m.ndim}")
        if a.axis_order == "yxz":
            m = np.transpose(m, (2, 0, 1))
        m = m > 0.5
        pix, thick = spi
        pix = pix * a.native_matrix / m.shape[2]
        f = morph_features(m, pix, thick, sim, Ext)
    except Exception as e:
        return {"cohort": cohort, "pid": pid, "morph_error": f"{type(e).__name__}: {str(e)[:70]}"}
    f.update(cohort=cohort, pid=pid)
    return f


def main():
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from shape_panel_extract import nc, find_excel, pid_str
    p = argparse.ArgumentParser()
    p.add_argument("--morph_dir", required=True, help="folder containing radiomicsutil/ and Extract_3D_features_batch.py")
    p.add_argument("--base", required=True)
    p.add_argument("--mask_template", required=True)
    p.add_argument("--spacing_csv", required=True)
    p.add_argument("--native_matrix", type=int, default=512)
    p.add_argument("--axis_order", default="zyx", choices=["zyx", "yxz"])
    p.add_argument("--cohorts", default="OP,RFA,TACE")
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--as_is", action="store_true", help="do NOT fix the package's voxel-count volume fallback (exactly the package's numbers)")
    p.add_argument("--out", default=None)
    a = p.parse_args()
    OUT = a.out or os.path.join(a.base, "final_figures_npj", "shape_panel")
    os.makedirs(OUT, exist_ok=True)
    cache = os.path.join(OUT, "morph_features_per_patient.csv")
    done = pd.read_csv(cache, dtype={"pid": str}) if os.path.exists(cache) else pd.DataFrame()
    okdone = set(zip(done.cohort, done.pid)) if len(done) else set()
    if len(done) and "morph_error" in done.columns:                 # retry earlier failures
        okdone = set(zip(done[done.morph_error.isna()].cohort, done[done.morph_error.isna()].pid))
        done = done[done.morph_error.isna()]
    s = pd.read_csv(a.spacing_csv, dtype={"pid": str})
    SPC = {(r.cohort, r.pid): (r.px_mm, r.thick_mm) for r in s.itertuples()}
    tasks = []
    for name in a.cohorts.split(","):
        xl = find_excel(a.base, name)
        if xl is None:
            continue
        d = nc(pd.read_excel(xl))
        pidcol = next((k for k in ("pid", "pid_y", "pid_x") if k in d.columns), None)
        n_c = 0
        for pid in d[pidcol].map(pid_str):
            if (name, pid) in okdone or (name, pid) not in SPC:
                continue
            path = a.mask_template.format(cohort=name, cohort_lower=name.lower(), pid=pid)
            if not os.path.exists(path):
                continue
            tasks.append((name, pid, path, SPC[(name, pid)], a))
            n_c += 1
            if a.limit and n_c >= a.limit:
                break
    print(f"to extract with the morphology package: {len(tasks)} patients (already done: {len(okdone)})")
    if not tasks:
        return
    from joblib import Parallel, delayed
    rows = Parallel(n_jobs=a.jobs, verbose=5)(delayed(run_one)(t) for t in tasks)
    new = pd.DataFrame(rows)
    res = pd.concat([done, new], ignore_index=True) if len(done) else new
    res.to_csv(cache, index=False)
    nok = int(new["morph_volume"].notna().sum()) if "morph_volume" in new.columns else 0
    print(f"saved {cache}: {len(res)} rows; new with features: {nok}/{len(new)}")
    if "morph_error" in new.columns and new.morph_error.notna().any():
        print("errors:\n", new.morph_error.value_counts().head(5).to_string())


if __name__ == "__main__":
    main()
