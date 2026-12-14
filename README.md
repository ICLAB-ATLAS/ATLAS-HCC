# ATLAS: automated multiphase CT segmentation and volumetric biomarkers for hepatocellular carcinoma

Code for the manuscript "Automated multiphase CT-derived volumetric biomarkers inform prognosis in hepatocellular carcinoma".

ATLAS segments liver tumors on multiphase CT (non-contrast, arterial, portal venous), and derives total tumor volume (TTV), tumor burden ratio (TBR) and non-tumor liver volume (NTV). The clinical part builds an imaging marker from TTV and 3D tumor morphology, tests its association with survival, and computes an individual risk score.

## Not included
Patient data (CT images, clinical tables) and trained model weights are not shared, because they come from hospital patients and cannot be released. The code lets you retrain on your own data.

## Installation
```
pip install -r requirements.txt
```

## 1. Segmentation: `atlas_pipeline.py`
One file with preprocessing, ATLAS and liver model training, post-processing and inference.

Data layout for ATLAS training (one folder per cohort or split; each slice a 2D `.npy`):
```
<folder>/<patient>/N/<slice>.npy      non-contrast
<folder>/<patient>/A/<slice>.npy      arterial
<folder>/<patient>/P/<slice>.npy      portal venous
<folder>/<patient>/mask/<slice>.npy   tumor mask (0/1)
```
Liver data: `<folder>/<patient>/image.npy` and `mask.npy` (arrays of shape [slices, H, W]).

Train ATLAS (slices without tumor are removed from training folders only; add `:keep` to keep them):
```
python atlas_pipeline.py atlas --train_dir TRAIN1 TRAIN2:keep --val_dir VAL --test_dir TEST --output_dir out
```
Fine-tune the liver model:
```
python atlas_pipeline.py liver --train_dir L_TRAIN --val_dir L_VAL --pretrained liver_base.pth --output_dir out
```
Run a new patient (`N.npy`, `A.npy`, `P.npy`, each [slices, H, W]; spacing in mm from the DICOM header):
```
python atlas_pipeline.py predict --patient_dir PATIENT --atlas_weights atlas.pth --liver_weights liver.pth \
       --pixel_spacing 0.7 --slice_thickness 5 --output_dir out
```
Post-processing: `--postprocess simple` (default; minimum 30 pixels per slice, 3D components spanning at least 2 slices, liver extent plus or minus 3 slices), `advanced` (liver and body masking, slice repair, fragment removal) or `none`.
Output: `tumor_mask.npy`, `liver_mask.npy` and `biomarkers.json` (TTV, liver volume, TBR, NTV).

Settings: Adam, learning rate 1e-4, batch size 8, up to 200 epochs, early stopping on validation Dice (patience 20), learning rate halved after 10 epochs without improvement, loss 0.4 Focal + 0.4 Dice + 0.2 BCE. Preprocessing: per-slice z-score, 2nd-98th percentile clipping, rescaling to [0, 1], resizing to 256 x 256.

## 1b. Segmentation evaluation: `evaluate_segmentation.py`
Dice, recall, precision and IoU at slice and patient level, Global Dice, results by tumor size (<2, 2-3, 3-5, >5 cm) and lesion count, and patient-level detection sensitivity with 95% CI. Input: predicted and reference masks (one `.npy` per patient, same file name, shape [slices, H, W]) and a table with the clinician-measured tumor size (`pid`, `tumor_size_cm`) for the size groups.
```
python evaluate_segmentation.py --pred_dir PRED --gt_dir GT --size_csv sizes.csv --group_csv groups.csv --out_dir results
```

## 2. Clinical analysis (`clinical/`)
Each script takes its input and output locations on the command line (`python <script>.py --help`). Inputs are Excel tables with one row per patient (`pid`, `total_tumor_volume_cc`, `liver_volume_cc`, follow-up time, event, clinical variables), one file per cohort named `biomarkers_<COHORT>.xlsx`.

| Step | Script | What it does |
|---|---|---|
| 1 | `biomarkers.py` | TTV, liver volume, TBR (TTV / liver volume x 100) and NTV (liver volume - TTV) from masks or a patient table |
| 2 | `cutoffs.py` | Youden cutoffs for TTV, TBR and NTV per treatment cohort, with Kaplan-Meier and log-rank test |
| 3 | `morphology_features.py` | 3D tumor shape features from the predicted tumor masks (requires the 3D morphology package, see below) |
| 4 | `survival_analysis.py` | imaging marker (ridge Cox morphology score residualized on log10 TTV), multivariable Cox models, repeated 5-fold held-out C-index, decision curves; `--freeze` writes the final internal model to `frozen_model.json` |
| 5 | `risk_score.py` | individual risk score, Youden cutoff, and 12-, 36- and 60-month survival from the frozen model |
| 6 | `external_validation.py` | applies the frozen model and locked cutoff, unchanged, to each external cohort |
| 7 | `external_continuous_ttv.py` | continuous TTV Cox model in the external cohorts |

`frozen_model.json` is created by step 4 on your own data; it is not distributed because it is derived from patient data.

3D morphology package: step 3 calls a separate radiomics package for 3D shape features (`radiomicsutil`). It is not part of this repository. Place it in a folder and pass that folder with `--morph_dir`.

## Citation
Please cite the manuscript when using this code.

## License
To be added.