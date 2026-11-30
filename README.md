# Skin Cancer Prediction — CNN
A CNN notebook, with a full 30-cell EDA and a
documented small verified run. The notebook CNN was **not** trained locally
(no TensorFlow/PyTorch in this environment); the verified run uses
handcrafted image features + a classifier on the full 270-image dataset.
Full detail: [`REPORT.md`](REPORT.md).
- **Dataset:** Skin Cancer Dataset (`shashanks1202/skin-cancer-dataset`, MIT) — 270 images, 224×224 RGB: malignant 240 (88.89%), benign 30 (11.11%)
- **Notebook:** `skin-cancer-97.ipynb` (44 code cells, 0 markdown cells, executed, no errors)
- **Full report:** `REPORT.md`
## Results (verified small run — full 270-image dataset, stratified 80/20, seed 42)
Features: 1,053 dims = 32×32 grayscale pixels (1,024) + 8-bin RGB
histograms (24) + intensity stats (5). Positive class = malignant.
| Model | Train accuracy | Validation accuracy (n=54) | Val precision | Val recall | Val F1 | Val ROC-AUC | 5-fold CV accuracy |
|---|---|---|---|---|---|---|---|
| Majority baseline | 0.8889 | 0.8889 | 0.8889 | 1.0000 | 0.9412 | — | — |
| Logistic Regression (PCA 50) | 0.9954 | **0.9074** | 0.9574 | 0.9375 | 0.9474 | **0.8438** | **0.8612 ± 0.0289** |
| SVM RBF (PCA 50) | 0.8981 | 0.8333 | 0.9333 | 0.8750 | 0.9032 | 0.7222 | 0.8056 ± 0.0453 |
| Small MLP (PCA 30) | 0.9907 | 0.8519 | 0.8846 | 0.9583 | 0.9200 | 0.7778 | 0.8566 ± 0.0304 |
The SVM validates *below* the majority baseline; the MLP predicts all 6
benign validation images as malignant (benign recall 0.0). All three models
## Sample images
![Sample grid](outputs/figures/eda07_sample_grid.png)
## Class balance
![Class balance](outputs/figures/eda05_class_balance.png)
Malignant 240 (88.89%), benign 30 (11.11%). Always-malignant = 0.8889.
## Confusion matrices (validation n=54)
![Confusion matrices](outputs/figures/confusion_matrices.png)
Logistic Regression [[4, 2], [3, 45]]; SVM [[3, 3], [6, 42]]; MLP
[[0, 6], [2, 46]] (rows = true, columns = predicted; benign first).
## ROC curves (validation n=54)
![ROC curves](outputs/figures/roc_curves.png)
## What's inside
- `skin-cancer-97.ipynb` — clean notebook: 44 code cells only (0 markdown cells), 30 EDA code cells (EDA 1–EDA 30),
handcrafted features, 3 models + baseline, validation (CV, confusion matrices, ROC, per-class reports, example-image prediction)
- `data/train_cancer/` — dataset (270 JPG images: benign 30, malignant 240)
- `outputs/figures/` — 22 PNG charts
- `outputs/tables/` — 19 CSV tables (model comparison, CV, classification report, EDA summary, …)
- `outputs/models/` — best model (`best_logreg_pca50.joblib`) + `run_summary.txt`
## Dataset
(**MIT**). All 270 images are 224×224 RGB JPG; 0 md5 duplicates; benign
files average 54.45 KB vs malignant 19.90 KB. The `train_cancer` folder
dataset attached to the kernel (id 5521547). Note: 23 numeric
filenames exist in both classes, so an ID alone does not identify an image.
## How to run
```bash
cd 17-skin-cancer-97
# download the dataset first if data/ is empty (6.6 MB):
-d shashanks1202/skin-cancer-dataset -p data --unzip
# execute (about 15 minutes):
~/workspace/venv_nb/bin/python -m nbconvert --to notebook --execute \
skin-cancer-97.ipynb \
--output skin-cancer-97.ipynb \
--ExecutePreprocessor.timeout=7200
```
Runs in about 15 minutes and regenerates `outputs/figures/`,
`outputs/tables/` and `outputs/models/`. The verified run was executed
from a copy in `/tmp` because the home filesystem twice refused writes
with "Disk quota exceeded" mid-run; the finished notebook and outputs
were copied back and verified.
