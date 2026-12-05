# Skin Cancer Classification: Hand-Crafted Colour, Texture and Border Features

Classify skin lesions as benign or malignant from 270 photographs (30 benign, 240 malignant) with 45 hand-crafted features per image — ranked by ROC-AUC, with malignant recall as the safety metric and file size deliberately excluded as a leak.

## Results

| Model | Train accuracy | CV accuracy | Test accuracy | Precision | Recall (malignant) | Recall (benign) | F1 | ROC-AUC | Avg precision |
|---|---|---|---|---|---|---|---|---|---|
| XGBoost | 1.0000 | 0.9167 | 0.9259 | 0.9583 | 0.9583 | 0.6667 | 0.9583 | 0.7535 | 0.9489 |
| Random Forest | 1.0000 | 0.9168 | 0.9444 | 0.9412 | 1.0000 | 0.5000 | 0.9697 | 0.7500 | 0.9436 |
| SVM (RBF, tuned) | 1.0000 | 0.9308 | 0.9259 | 0.9231 | 1.0000 | 0.3333 | 0.9600 | 0.6736 | 0.9040 |
| Logistic Regression | 0.8750 | 0.8200 | 0.8333 | 0.9333 | 0.8750 | 0.5000 | 0.9032 | 0.6493 | 0.9271 |
| Majority baseline | 0.8889 | — | 0.8889 | 0.8889 | 1.0000 | 0.0000 | 0.9412 | — | — |

- Test set: **54 held-out images** (6 benign, 48 malignant).
- Best model by ROC-AUC: **XGBoost (0.7535)**. Random Forest has the highest test accuracy (0.9444) but lower ROC-AUC and benign recall 0.5000 — accuracy is not the ranking metric here.
- The majority baseline already scores 0.8889 accuracy; one test image is worth 1.85 accuracy points and 16.7 benign-recall points.
- File size is deliberately **not** a feature: benign files average 54.45 KB vs malignant 19.90 KB — a compression artefact, not a diagnostic signal.
- Train–test gap for XGBoost: **0.0741**; quality-gate verdict **ceiling-limited**.
- Final live demo in the notebook: **3/3 CORRECT** on the first three held-out test images.

## Data

Skin-cancer image set: 270 photographs, benign 30 / malignant 240 (88.89%). 45 features per image: DCT 17, LBP 10, intensity 5, colour 7, saturation 2, border/asymmetry 4. Benign images are redder and more saturated (saturation 0.3695 vs 0.2812); mean intensity is almost identical (0.6155 vs 0.6148). The image files are **not** shipped in the repository; the figures below are the notebook's own plots.

![Sample images, 4 benign + 4 malignant](figures/sample-images.png)

![ROC curves on the held-out test set (n=54, 6 benign)](figures/roc-curves.png)

![Final prediction demo — first 3 test images](figures/demo-images.png)

## Files

- `17-skin-cancer-github.ipynb` — the full analysis, 32 code cells, executed with stored outputs (0 errors). Loads the cached feature table, tunes the SVM, cross-validates four models, and evaluates on the held-out test set.
- `REPORT.md` — the complete report: gap, innovation, methodology, dataset, results, validation, prediction demo, future plan, references, and rerun notes.
- `figures/` — the notebook's own plot outputs: sample images, colour boxplots, correlation heatmap, ROC curves, confusion matrices, and the prediction demo.

## Rerunning

Python 3.12.3 with NumPy, pandas, Matplotlib, Seaborn, Pillow, scikit-image, SciPy, scikit-learn and XGBoost. Place the image folder under `data/train_cancer` next to the notebook (not shipped in the repo); the cached `features.csv` (270 rows) in the working folder is loaded directly when present. Run top to bottom — it regenerates `results_summary.csv`. All random seeds are fixed (`random_state=42`), so a rerun gives the same numbers.
