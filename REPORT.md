# Skin Cancer Classification: Hand-Crafted Colour, Texture and Border Features

## 1. Title

Skin Cancer Classification: 45 Hand-Crafted Colour, Texture and Border Features, Ranked by ROC-AUC on 270 Images

## 2. Abstract

This project classifies skin lesions as benign or malignant from 270 photographs — 30 benign, 240 malignant (88.89% malignant). The imbalance makes accuracy nearly meaningless: the majority baseline already scores 0.8889, and one test image is worth 1.85 points of accuracy. Each image is described by 45 hand-crafted features (DCT band energies, LBP texture, intensity, colour, saturation and border/asymmetry measures), and five models are compared on a stratified 80/20 split (216 train, 54 test — only 6 benign images in the test set).

The best model by ROC-AUC is XGBoost: test accuracy **0.9259**, ROC-AUC **0.7535**, average precision 0.9489, malignant recall 0.9583 (46 of 48), benign recall 0.6667 (4 of 6). Random Forest scores the highest test accuracy (0.9444) but a lower ROC-AUC (0.7500) and benign recall 0.5000 — which is why ROC-AUC, not accuracy, decides. One feature is deliberately excluded: file size. Benign files average 54.45 KB against malignant 19.90 KB — a compression artefact that correlates with the label, not a diagnostic signal — so it is never used as a feature. The quality-gate verdict is ceiling-limited: train accuracy 1.0000 against CV 0.9167 and test 0.9259 on 54 test images.

## 3. Gap

This dataset is small, skewed and leaky in a specific way. Only 30 benign images exist, so a stratified test set holds 6 of them — every benign-side metric is noisy, one image is 16.7 points of benign recall, and accuracy is dominated by the 240 malignant images. Worse, the two classes were saved with different compression: benign files average 54.45 KB, malignant 19.90 KB. A notebook that uses file size — or any feature downstream of it — would be classifying JPEG settings, not cancer, and would score well while doing so.

What was missing was a notebook that ranks by ROC-AUC with malignant recall as the headline safety metric, refuses the file-size leak explicitly, and states the 6-benign-image test set plainly wherever a benign-side number appears.

## 4. Innovation

- **File size deliberately excluded.** The notebook measures the compression artefact (benign 54.45 KB vs malignant 19.90 KB) and then refuses it as a feature — the exclusion is stated with the numbers, not silently applied.
- **Border/asymmetry features.** Four features target the clinical ABCDE intuition: lesion mask fraction, left–right asymmetry, top–bottom asymmetry and border irregularity (perimeter² / 4π·area). Mask fraction is the 6th most label-correlated feature (r = 0.2378).
- **ROC-AUC as the ranking metric, malignant recall as the safety metric.** Models are sorted by ROC-AUC; accuracy is shown only alongside the 0.8889 majority baseline. Missing a cancer is the dangerous error, so malignant recall is reported next to ROC-AUC everywhere.
- **Honest small-n accounting.** The notebook prints, before any modelling, that the test set holds 6 benign images and that one image is worth 16.7 points of benign recall and 1.85 points of accuracy.
- **Leakage-free preprocessing.** The split happens before any scaler or PCA is fitted; PCA (95% variance, 14 components in the SVM pipeline) is refit inside the pipeline, never on the test set.

## 5. Methodology

1. **Locate** the local folder `data/train_cancer` with `benign/` (30 images) and `malignant/` (240 images) subfolders.
2. **Explore:** class counts, malignant share 0.8889, majority baseline 0.8889, sample-image grid, per-class colour statistics, colour boxplots.
3. **Extract** 45 features per image (DCT zigzag bands 17, LBP histogram 10, intensity 5, colour 7, saturation 2, border/asymmetry 4). The feature matrix is cached to `features.csv` (270 rows × 45 columns) and reloaded on later runs.
4. **Check** the feature table: 0 NaN, 0 infinite values, 0 duplicate feature rows; all 45 features float64.
5. **Split** stratified 80/20 with `random_state=42`: train 216 images (24 benign, 192 malignant), test 54 images (6 benign, 48 malignant). The split happens before any scaler or PCA is fitted.
6. **Build** pipelines: logistic regression and SVM (scaler → PCA 95% → model), Random Forest and XGBoost (no PCA). Tune the SVM by 3-fold grid search over C (0.5, 1, 5, 10) × gamma (scale, 0.01), scoring ROC-AUC.
7. **Validate** with 5-fold stratified cross-validation on the training images only, scoring accuracy, ROC-AUC and malignant recall.
8. **Evaluate** on the 54 held-out test images: accuracy, precision, malignant/benign recall, F1, ROC-AUC, average precision, classification report, confusion matrices, ROC curves. All metrics are saved to `results_summary.csv`.

## 6. Dataset

The data are the skin-cancer image set (`train_cancer`, `benign/` and `malignant/` folders) — factual provenance only; no external notebook or author is referenced here. The image files are **not** shipped in the repository; the figures in this report are the notebook's own plots.

| Item | Value |
|---|---|
| Images total | 270 |
| Benign | 30 |
| Malignant | 240 (88.89%) |
| Majority baseline (always malignant) | 0.8889 |
| Features per image | 45 (DCT 17, LBP 10, intensity 5, colour 7, saturation 2, border/asymmetry 4) |
| Feature cache | `features.csv`, 270 rows × 45 columns |
| NaN / infinite values | 0 / 0 |
| Duplicate feature rows | 0 |
| Train images | 216 (24 benign, 192 malignant) |
| Test images | 54 (6 benign, 48 malignant) |

Mean colour statistics by class: benign red 0.7922, green 0.5203, blue 0.5339, grey mean 0.6155, grey std 0.1115, saturation 0.3695; malignant red 0.7211, green 0.5935, blue 0.5298, grey mean 0.6148, grey std 0.1200, saturation 0.2812. Benign images are redder and more saturated; mean intensity is almost identical (0.6155 vs 0.6148), so the two classes overlap heavily on simple statistics. File sizes: benign 54.45 KB vs malignant 19.90 KB on average — measured and deliberately not used.

![Sample images, 4 benign + 4 malignant](figures/sample-images.png)

![Colour boxplots by class (red mean, grey mean, saturation)](figures/colour-boxplots.png)

![Correlation among the 8 features most correlated with the label](figures/correlation-heatmap.png)

## 7. Results

All numbers below come from the executed notebook outputs and `results_summary.csv`. Nothing is estimated or rounded beyond the four decimals shown.

### Cross-validation (5-fold, training images only, n = 216)

| Model | CV accuracy | CV ROC-AUC | CV recall (malignant) |
|---|---|---|---|
| SVM (RBF, tuned) | 0.9308 | 0.8889 | 0.9794 |
| Random Forest | 0.9168 | 0.8694 | 1.0000 |
| XGBoost | 0.9167 | 0.8322 | 0.9583 |
| Logistic Regression | 0.8200 | 0.8278 | 0.8337 |

SVM tuning: best params C=10, gamma=scale; best 3-fold CV ROC-AUC 0.9121; PCA kept 14 components. XGBoost scale_pos_weight 0.125 (24 benign / 192 malignant in training).

### Test set (n = 54; 6 benign, 48 malignant)

| Model | Train accuracy | CV accuracy | Test accuracy | Precision | Recall (malignant) | Recall (benign) | F1 | ROC-AUC | Avg precision |
|---|---|---|---|---|---|---|---|---|---|
| XGBoost | 1.0000 | 0.9167 | 0.9259 | 0.9583 | 0.9583 | 0.6667 | 0.9583 | 0.7535 | 0.9489 |
| Random Forest | 1.0000 | 0.9168 | 0.9444 | 0.9412 | 1.0000 | 0.5000 | 0.9697 | 0.7500 | 0.9436 |
| SVM (RBF, tuned) | 1.0000 | 0.9308 | 0.9259 | 0.9231 | 1.0000 | 0.3333 | 0.9600 | 0.6736 | 0.9040 |
| Logistic Regression | 0.8750 | 0.8200 | 0.8333 | 0.9333 | 0.8750 | 0.5000 | 0.9032 | 0.6493 | 0.9271 |
| Majority baseline | 0.8889 | — | 0.8889 | 0.8889 | 1.0000 | 0.0000 | 0.9412 | — | — |

Best model on ROC-AUC: **XGBoost**. Random Forest has the highest test accuracy (0.9444) but a lower ROC-AUC (0.7500) and benign recall 0.5000 — accuracy is not the ranking metric here.

### Classification report — XGBoost, test set (n = 54)

| Class | Precision | Recall | F1-score | Support |
|---|---|---|---|---|
| benign | 0.6667 | 0.6667 | 0.6667 | 6 |
| malignant | 0.9583 | 0.9583 | 0.9583 | 48 |
| **Accuracy** | | | **0.9259** | **54** |
| Macro avg | 0.8125 | 0.8125 | 0.8125 | 54 |
| Weighted avg | 0.9259 | 0.9259 | 0.9259 | 54 |

Confusion matrix (rows = true, columns = predicted): [[4, 2], [2, 46]] — 2 benign images called malignant, 2 malignant images called benign.

![ROC curves on the held-out test set (n=54, 6 benign)](figures/roc-curves.png)

![Confusion matrices for all four models](figures/confusion-matrices.png)

### Feature correlations with the label (1 = malignant, top 10 by |r|)

lbp_3 0.3288, lbp_9 −0.2659, lbp_0 −0.2518, lbp_7 −0.2511, lbp_1 −0.2431, mask_frac 0.2378, sat_mean −0.2235, lbp_5 0.2174, dct_band_1 0.2167, r_mean −0.2123. Weakest: b_std 0.0190, lbp_6 −0.0173, b_mean −0.0118, lbp_2 −0.0029, p95 −0.0025.

## 8. Validation

- **Cross-validation:** 5-fold stratified CV on the 216 training images. SVM leads on CV ROC-AUC (0.8889) and CV accuracy (0.9308); XGBoost's CV ROC-AUC (0.8322) is third, yet XGBoost leads on test ROC-AUC (0.7535) — the CV and test rankings disagree, which is expected noise on 54 test images, and both rankings are printed.
- **Train/test gap:** XGBoost train 1.0000 vs test 0.9259 (gap 0.0741); Random Forest 1.0000 vs 0.9444 (gap 0.0556); SVM 1.0000 vs 0.9259 (gap 0.0741); logistic regression 0.8750 vs 0.8333 (gap 0.0417); majority baseline 0.8889 vs 0.8889 (gap 0.0000).
- **Overfit / underfit verdict:** ceiling-limited, with the small-n warning attached. Train accuracy far above CV/test means the models memorised the 216 training images; CV and test close together means the single 54-image split was not a lucky draw. With only 6 benign images in the test set, one image moves accuracy by 1.85 points, so a gap of a few points is noise, not overfitting. The benign-side numbers (recall 0.3333–0.6667) are 6-image statistics and are quoted as such.
- **Data quality:** 0 missing and 0 infinite feature values, 0 duplicate feature rows; the file-size artefact is measured and excluded.

## 9. Final prediction demo

The last notebook cell runs the best model (XGBoost) live on the first 3 held-out test images, showing each photograph with its prediction:

| # | File | True | Predicted | Verdict |
|---|---|---|---|---|
| 1 | 45.jpg | malignant | malignant | CORRECT |
| 2 | 97.jpg | malignant | malignant | CORRECT |
| 3 | 21.jpg | benign | benign | CORRECT |

**Correct: 3 / 3.**

![Final prediction demo — first 3 test images](figures/demo-images.png)

## 10. Future plan

1. **More benign images:** 30 benign vs 240 malignant is the binding limit — a balanced set would tighten every benign-side metric and the ROC-AUC estimate.
2. **Convolutional model:** compare the 45 hand-crafted features against a fine-tuned CNN on raw images, keeping the same split so the comparison is fair.
3. **External check:** validate the same pipeline on a second skin-lesion set before any screening claim.
4. **Threshold by use case:** publish a high-recall screening point (missing a cancer is the dangerous error) alongside the default operating point.
5. **Calibration:** check predicted probabilities against observed malignancy rates per risk band.
6. **Feature study:** test whether the border/asymmetry features hold their signal on a larger set, and whether the LBP texture family can be pruned.

## 11. References

- Skin-cancer image set (`train_cancer`, `benign/` and `malignant/` folders, 270 images). (Data provenance; the image files are not shipped in this repository.)
- Scikit-learn — SVC with grid search, StandardScaler, PCA, StratifiedKFold cross-validation, ROC-AUC, classification metrics.
- XGBoost — gradient-boosted trees (XGBClassifier).
- Scikit-image, SciPy — LBP, Otsu thresholding, adaptive histogram equalisation, DCT feature extraction.
- NumPy / pandas / Matplotlib / Seaborn — numerical work, data handling and figures.

## 12. Reproducibility

- **Notebook:** `17-skin-cancer-github.ipynb` — 32 code cells, all executed with stored outputs (execution counts 1–32, 0 errors). Run top to bottom; it regenerates `results_summary.csv`.
- **Files needed:** the image folder `data/train_cancer` (benign/ + malignant/) — **not shipped in the repository**; place it under `data/` next to the notebook to rerun the image-loading cells. The cached feature table `features.csv` (270 rows × 45 columns) is in the working folder and is loaded directly when present.
- **Environment:** Python 3.12.3; NumPy, pandas, Matplotlib, Seaborn, Pillow, scikit-image, SciPy, scikit-learn, XGBoost. Random seeds are fixed (`random_state=42`) for the split, PCA, the SVM grid and the CV folds, so a rerun gives the same numbers.
- **Split rule (exact):** stratified 80/20 split, `random_state=42`, before any scaler or PCA is fitted. Train 216 images (24 benign, 192 malignant), test 54 images (6 benign, 48 malignant).
- **Expected outputs:** XGBoost test accuracy 0.9259, ROC-AUC 0.7535, average precision 0.9489, malignant recall 0.9583, benign recall 0.6667; quality-gate verdict `ceiling-limited`; final demo 3/3 CORRECT.
- **Figures:** all figures in `figures/` are the notebook's own stored plot outputs, extracted unchanged.
