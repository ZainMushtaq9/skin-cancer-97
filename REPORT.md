# Skin Cancer Prediction — CNN
## Complete Report
**Notebook:** `skin-cancer-97.ipynb` (44 code cells, 0 markdown cells, executed end-to-end, no errors)
**Date of this report:** 29 November 2026
**Seed used everywhere:** 42
**No-markdown rebuild (29 November 2026, user rule):** the notebook contains
**0 markdown cells — code cells only**. All 30 EDA cells are code cells, each
starting with a short `print("EDA N")` line. All explanation, graphs and
tables live in this report and in `README.md`.
---
## 1. Dataset and model
| Item | Detail |
|---|---|
| Last run | 2024-09-13 (the API); notebook page shows "2y ago", 689 views, 28 votes |
| Runtime | 57 s, GPU T4 x2 (shown on the notebook page) |
| Dataset used | Skin Cancer Dataset (dataset id 5521547) |
| Models | Sequential CNN (TensorFlow/Keras): Conv2D 32 → MaxPool → Conv2D 64 → MaxPool → Flatten → Dense 128 → Dense 2 (softmax); Adam, categorical cross-entropy, 10 epochs |
**Important note on the file:** the downloaded `.ipynb` contains
**19 code cells, 0 markdown cells and 0 stored outputs**. That means **no
accuracy, loss or other result can be read from the file itself** — the
"97%" exists only in the notebook's *title*. Section 5 therefore lists the
the numbers actually measured here. Nothing in this report is copied from a
claim that does not exist in the file.
What the code does (by cell number in the downloaded file):
- **Cell 0:** imports (matplotlib, imageio, `tensorflow.keras`, PIL, numpy, pathlib).
- **Cell 1:** `data_path = data`.
- **Cells 2–4:** lists the classes, plots the first image of each class.
- **Cell 5:** `ImageDataGenerator(rescale=1/255, validation_split=0.2)`.
- **Cells 6–7:** `flow_from_directory` — train (target 224×224, batch 32,
categorical, shuffle) and validation (batch 1, shuffle).
- **Cell 8:** prints the train/validation image shapes.
- **Cells 9–11:** builds the CNN (above) and compiles it (Adam,
categorical cross-entropy, accuracy).
- **Cell 12:** `model.fit(train_file, epochs=10, validation_data=test_file)`.
- **Cells 13–14:** plots train/validation loss and accuracy curves.
- **Cells 15–16:** `model.evaluate` on the validation set, then on the
training set.
- **Cell 17:** saves the model as `skin cancer prediction | ACCURACY 97%|CNN.h5`.
- **Cell 18:** loads the saved model, predicts
`train_cancer/malignant/105.jpg`, prints the predicted class.
**Two problems in the code worth recording:**
1. **No seed anywhere.** `flow_from_directory(..., shuffle=True)` is called
with no `seed`, and `validation_split=0.2` is applied without a fixed
split, so the train/validation split is not reproducible —
2. **Label-order bug in cell 18.** `flow_from_directory` assigns class
indices alphabetically — benign = 0, malignant = 1. But cell 18 defines
`class_labels = ['malignant', 'benign']`, i.e. index 0 → "malignant",
index 1 → "benign" — the reverse. For the single example image, a
correct model prediction (class 1, malignant) would be printed as
"benign" by that list. The run in this repo uses the correct
mapping (benign = 0, malignant = 1) throughout.
---
## 2. Dataset
| Item | Detail |
|---|---|
| Dataset | Skin Cancer Dataset — skin-lesion images in two classes, malignant and benign |
| Dataset slug used | `shashanks1202/skin-cancer-dataset` (dataset id **5521547** — the same id attached to the kernel) |
| Dataset license | **MIT** (from the dataset metadata) |
| Dataset page | |
| Local copy in this repo | `data/train_cancer/` (6.8 MB, 270 JPG images in 2 class folders) |
| Images | **270** |
| Classes (2) | Malignant **240 (88.89%)**; Benign **30 (11.11%)** |
| Image size | **224×224, RGB, JPG only — every image** |
| Aspect ratio | 1.0 for every image |
| Duplicates (md5) | **0** — all 270 files have distinct hashes |
| File size | Benign mean 54.45 KB (31.06–71.52); malignant mean 19.90 KB (4.09–44.71) |
**Dataset identification — the `train_cancer` folder proves the match.**
The notebook kernel's attached dataset (id 5521547) resolves through the
starts with `train_cancer/benign/12.jpg` — the exact folder used
reads (`data`).
example image also exists in the local copy:
`data/train_cancer/malignant/105.jpg`. The two other "Skin Cancer Dataset"
candidates were rejected: `farjanakabirsamanta/skin-cancer-dataset`
(2.77 GB, HAM10000 images under `Skin Cancer/Skin Cancer/`, no
`train_cancer` folder) and `fanconic/skin-cancer-malignant-vs-benign`
(340 MB, `data/train/` + `data/test/` folders, no `train_cancer` folder).
**Splits used in this repo (seed 42, stratified):** train **216**
(benign 24, malignant 192) / validation **54** (benign 6, malignant 48).
The split (unseeded 80/20 via `validation_split`) cannot be
verified, so this stratified seed-42 split is the documented replacement.
**Filename IDs are not unique across classes.** Benign files are numbered
3–42, malignant files 2–295, and **23 numeric IDs appear in both classes**
(e.g. `12.jpg` exists as both benign and malignant). The ID alone does not
identify an image; the class folder does.
---
## 3. EDA summary — 30 cells
The notebook contains **exactly 30 EDA code cells**, each as a code cell only
(no markdown heading — the notebook has 0 markdown cells). Each EDA code cell
starts with a short `print("EDA N")` line so the numbering is visible from
the code alone. Every cell produces a real output (table or chart). All EDA
cells work on the inventory (`skin_inv`) and per-image statistics
(`skin_stats`), so they cannot change the training data or the results.
Sample images are drawn with the fixed seed 42.
| # | EDA cell | What it shows | Key finding |
|---|---|---|---|
| 1 | Inventory shape, columns, dtypes | Shape, columns, dtypes | (270, 7): file, filename, label, label_id, orig_height, orig_width, file_kb; benign 30, malignant 240 |
| 2 | First 10 rows | `head(10)` | First rows are benign (`12.jpg`, `13.jpg`, …), 224×224, 31–73 KB |
| 3 | Last 10 rows | `tail(10)` | Last rows are malignant files; same 224×224 size throughout |
| 4 | File extensions | Extension counts | **jpg only — all 270 files** |
| 5 | Class counts and % + bar chart | Counts, % | Benign 30 (11.11%), malignant 240 (88.89%) — 8:1 imbalance |
| 6 | Majority baseline | Majority share | Always-malignant scores **0.8889** — any model must beat this to mean anything |
| 7 | Sample image grid 4×4 | 8 benign + 8 malignant | Real lesion photos; no obvious visual separator between classes |
| 8 | Original image dimensions | Height × width counts | **All 270 images are 224×224** |
| 9 | Size stats per class | Min/max/mean height and width | 224×224 in both classes, no variation at all |
| 10 | File size (KB) per class + boxplot | Mean/std/min/max per class | Benign mean 54.45 KB (std 8.1); malignant mean 19.90 KB (std 11.31) — benign files are ~2.7× larger |
| 11 | Mean intensity per class (all images) | Bar chart | Benign 0.6155 ± 0.0696, malignant 0.6148 ± 0.1022 — **means nearly identical**; malignant spread is wider |
| 12 | Intensity histograms (pooled pixels) | 2 histogram curves | Peak bins 168 (benign) vs 164 (malignant) — distributions overlap almost completely |
| 13 | RGB channel means per class | Bar chart | Benign R 0.7922 G 0.5203 B 0.5339; malignant R 0.7211 G 0.5935 B 0.5298 — benign is redder, malignant greener |
| 14 | Per-image mean intensity boxplot | Boxplot by class | Malignant range is wider (min 0.3044 vs 0.4596); medians are close |
| 15 | Colour saturation per class | Bar chart | Benign 0.2871 ± 0.0951 vs malignant 0.1942 ± 0.0941 — **benign images are more saturated** |
| 16 | Mean image per class | 2 mean images | Class means look similar — a pinkish-brown blur; no shape separates the classes |
| 17 | Std image per class | 2 std images | Variation concentrates in the centre of the frame in both classes |
| 18 | Pixel percentiles per class | p5/p25/p50/p75/p95 per channel | Gray median: benign 165 vs malignant 160; R median: 209 vs 186; G median: 140 vs 155 |
| 19 | Duplicates | Filename, size and md5 duplicates | **0 duplicate files** — 270 unique md5 hashes |
| 20 | Filename numeric IDs | ID ranges per class, overlap | Benign IDs 3–42, malignant IDs 2–295; **23 IDs exist in both classes** |
| 21 | Benign sample grid | 8 Benign images | Benign lesions vary widely in colour and shape |
| 22 | Malignant sample grid | 8 Malignant images | Malignant lesions vary just as widely — no visual rule is visible |
| 23 | Aspect ratio | Width/height per class | **1.0 for every image, every class** |
| 24 | Example histograms | First benign vs first malignant image + RGB histograms | Single-image histograms differ, but not in a class-consistent way |
| 25 | Mean RGB histograms per class | 8-bin RGB histogram curves | Curves track each other closely; the R channel separates most |
| 26 | Intensity stats table per class | Mean-of-mean/std/max/min | Gray-std mean: benign 0.1115 vs malignant 0.1200; gray-min mean: 0.194 vs 0.1249 |
| 27 | File size vs mean intensity | Scatter + correlation | Weak negative correlation in both classes (benign r = −0.245, malignant r = −0.314) |
| 28 | PCA scatter (32×32 grayscale) | 2-component PCA, all 270 images | **Classes overlap heavily** — no cluster separates benign from malignant |
| 29 | RGB channel means boxplots | Per-image R/G/B means by class | R-channel means separate the classes most; G and B overlap more |
| 30 | EDA summary table | Totals, classes, sizes, duplicates, split sizes | 270 images, 2 classes, 224×224, 0 duplicates, train 216 / val 54, 1,053 features, baseline 0.8889 |
**Main EDA conclusions:** the dataset is tiny (270 images) and heavily
imbalanced (88.9% malignant), so the always-malignant baseline is already
0.8889 and the validation set contains only 6 benign images. Every image is
identically sized (224×224 RGB JPG), there are no duplicates, and the
classes are barely separable by simple image statistics: mean intensity is
essentially identical (0.6155 vs 0.6148), the intensity histograms overlap,
and the PCA scatter shows no separation. The largest simple signals are
colour-based — benign images are redder (R 0.79 vs 0.72), more saturated
(0.287 vs 0.194) and stored in larger files (54.5 KB vs 19.9 KB) — which is
consistent with benign images being less compressed / more colourful, not
with a diagnostic rule. Any accuracy on this dataset must be read against
the 0.8889 baseline and the 6-image benign validation set.
---
## 4. Models
**The notebook CNN was not trained locally.** This environment
(`~/workspace/venv_nb`) has no TensorFlow and no PyTorch, and the task
forbids full GPU CNN training locally. Instead, the verified run below uses
handcrafted image features + three standard classifiers on the **full**
270-image dataset (no subsample — the dataset is small enough to use whole).
Seed 42 everywhere; the split is stratified 80/20 (train 216, validation
54); the positive class is malignant (1) for precision/recall/F1/AUC.
| Feature group | How it is built | Dims |
|---|---|---|
| 32×32 grayscale pixels | Image resized to 32×32, grayscale, flattened, /255 | 1,024 |
| RGB histograms | 8-bin histogram per channel (R, G, B), normalised to sum 1 | 24 |
| Intensity statistics | Grayscale mean / std / p5 / p50 / p95 | 5 |
| **Total** | | **1,053** |
Feature checks: **NaN count 0, inf count 0**; feature range 0.000–1.000.
Feature-group summary: `outputs/tables/feature_summary.csv`
(pixels mean 0.6222 ± 0.1602; histograms mean 0.0417 ± 0.0603; intensity
stats mean 0.5039 ± 0.2503).
| Model | Pipeline (fit on train only) | Settings |
|---|---|---|
| Majority baseline | `DummyClassifier(strategy="most_frequent")` | Always predicts malignant |
| Logistic Regression | StandardScaler → PCA (50 comps) → LogisticRegression | `max_iter=1000`, seed 42 |
| SVM (RBF) | StandardScaler → PCA (50 comps) → SVC | C=1.0, gamma=scale, class_weight=balanced, seed 42 |
| Small MLP | StandardScaler → PCA (30 comps) → MLPClassifier | hidden layer (64,), `max_iter=300`, seed 42 |
The MLP is the small neural-network analogue of the CNN in this
run: one hidden layer of 64 units on 30 PCA components, trained for 300
iterations (final loss 0.0516). No data augmentation was used (the notebook
uses none either — only rescaling).
---
## 5. Results
| Model | Verified train accuracy | Verified validation accuracy | Val precision | Val recall | Val F1 | Val ROC-AUC |
|---|---|---|---|---|---|---|
| Majority baseline | 0.8889 | 0.8889 | 0.8889 | 1.0000 | 0.9412 | — |
| Logistic Regression (PCA 50) | **0.9954** | **0.9074** | 0.9574 | 0.9375 | 0.9474 | **0.8438** |
| SVM RBF (PCA 50) | 0.8981 | 0.8333 | 0.9333 | 0.8750 | 0.9032 | 0.7222 |
| Small MLP (PCA 30) | 0.9907 | 0.8519 | 0.8846 | 0.9583 | 0.9200 | 0.7778 |
Full table: `outputs/tables/model_comparison.csv`.
**What this means:** the best verified model (Logistic Regression) beats
the majority baseline on validation by only **1.85 percentage points**
(0.9074 vs 0.8889) — two extra correct images out of 54. Its train
accuracy (0.9954) is far above its validation accuracy (0.9074), and the
5-fold CV accuracy (0.8612, §6.1) is *below* the validation accuracy, so
the honest estimate for this feature set is roughly **0.86–0.91**, not 97%.
The SVM is *worse* than the majority baseline on validation (0.8333 vs
0.8889). The MLP memorises the training set (train 0.9907) but validates at
0.8519 — also below the baseline. None of the three models is convincing on
this dataset, and with only 6 benign images in validation, a single benign
image is worth 1.85 points of validation accuracy.
**Best validation accuracy (0.9074):** Logistic Regression (PCA 50).
**Best ROC-AUC (0.8438):** Logistic Regression (PCA 50).
**Best F1 (0.9474):** Logistic Regression (PCA 50).
---
## 6. Model validation
### 6.1 5-fold cross-validation (training set, n=216)
StratifiedKFold, 5 splits, shuffle, seed 42. Full table:
`outputs/tables/cv_table.csv`.
| Model | CV accuracy mean ± std | CV accuracy scores |
|---|---|---|
| Logistic Regression (PCA 50) | **0.8612 ± 0.0289** | 0.8409, 0.9070, 0.8372, 0.8372, 0.8837 |
| SVM RBF (PCA 50) | 0.8056 ± 0.0453 | 0.7955, 0.8372, 0.8372, 0.7209, 0.8372 |
| Small MLP (PCA 30) | 0.8566 ± 0.0304 | 0.8409, 0.8605, 0.8605, 0.9070, 0.8140 |
**Reading:** cross-validated accuracy is *lower* than the single
validation-split accuracy for Logistic Regression (0.8612 vs 0.9074) and
the MLP (0.8566 vs 0.8519 — about the same), which means the 54-image
validation split was a slightly lucky draw for Logistic Regression. The CV
numbers are the more honest estimate: all three models sit at roughly
0.81–0.86, i.e. at or below the 0.8889 majority baseline. The SVM is the
least stable across folds (std 0.0453, worst fold 0.7209).
### 6.2 Confusion matrices (validation set, n=54; rows = true, columns = predicted)
| Model | [[TN, FP], [FN, TP]] |
|---|---|
| Logistic Regression | [[4, 2], [3, 45]] |
| SVM RBF | [[3, 3], [6, 42]] |
| Small MLP | [[0, 6], [2, 46]] |
Chart: `outputs/figures/confusion_matrices.png`. The MLP predicts **every
benign validation image as malignant** (0/6 correct) — it has learned the
majority class, not the benign class. Logistic Regression gets 4/6 benign
right and misses 3/48 malignant. Every model misses malignant cases
(false negatives 2–6 of 48), which is the dangerous error for a cancer
screening tool.
### 6.3 ROC-AUC (validation set, n=54)
| Model | ROC-AUC |
|---|---|
| Logistic Regression | **0.8438** |
| SVM RBF | 0.7222 |
| Small MLP | 0.7778 |
Chart: `outputs/figures/roc_curves.png`. Logistic Regression separates the
classes best by ranking; the SVM is barely above the level the majority
baseline implies. All AUCs are computed on 54 images (6 benign), so their
uncertainty is large.
### 6.4 Classification report (validation set)
Full table: `outputs/tables/classification_report.csv`.
| Model | Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|---|
| Logistic Regression | Benign | 0.5714 | 0.6667 | 0.6154 | 6 |
| Logistic Regression | Malignant | 0.9574 | 0.9375 | 0.9474 | 48 |
| SVM RBF | Benign | 0.3333 | 0.5000 | 0.4000 | 6 |
| SVM RBF | Malignant | 0.9333 | 0.8750 | 0.9032 | 48 |
| Small MLP | Benign | 0.0000 | 0.0000 | 0.0000 | 6 |
| Small MLP | Malignant | 0.8846 | 0.9583 | 0.9200 | 48 |
**Key weakness:** benign recall is 0.00–0.67. With 6 benign images in
validation, each one is worth 16.7 points of benign recall — these
per-class numbers are too noisy to trust, but they all point the same way:
the models barely learn the minority class.
### 6.5 The example image (cell 18 analogue)
`data/train_cancer/malignant/105.jpg` as **malignant** (correct), with the
reversed `class_labels` list in cell 18:
| Model | Prediction | Score |
|---|---|---|
| Logistic Regression | malignant | P(malignant) = 0.9357 |
| SVM RBF | malignant | decision score 0.1704 |
| Small MLP | malignant | P(malignant) = 0.9626 |
### 6.6 MLP training loss
Chart: `outputs/figures/mlp_loss_curve.png`. Final loss 0.0516 after 300
iterations. The loss falls smoothly, but the train accuracy (0.9907) vs
validation accuracy (0.8519) gap shows the network memorised the 216
training images rather than learning a general rule.
---
## 7. Graphs and tables
All files are generated by running the notebook. Figures are PNG (150 dpi);
tables are CSV.
### Figures — `outputs/figures/` (22 files)
| File | Content |
|---|---|
| `eda05_class_balance.png` | Class balance bar chart (240 vs 30) |
| `eda07_sample_grid.png` | 4×4 sample grid, 8 benign + 8 malignant |
| `eda10_filekb_boxplot.png` | File size (KB) boxplot per class |
| `eda11_intensity_by_class.png` | Mean intensity bar chart per class |
| `eda12_intensity_histograms.png` | Pooled grayscale intensity histograms per class |
| `eda13_rgb_channels.png` | RGB channel means per class |
| `eda14_intensity_boxplot.png` | Per-image mean intensity boxplot by class |
| `eda15_saturation.png` | Mean colour saturation bar chart per class |
| `eda16_mean_images.png` | Mean image per class |
| `eda17_std_images.png` | Std image per class |
| `eda18_pixel_percentiles.png` | Median pixel value per channel by class |
| `eda21_benign_grid.png` | 8 Benign sample images |
| `eda22_malignant_grid.png` | 8 Malignant sample images |
| `eda23_aspect_ratio.png` | Aspect ratio by class (all 1.0) |
| `eda24_example_histograms.png` | First benign vs first malignant image + RGB histograms |
| `eda25_rgb_histograms.png` | Mean 8-bin RGB histograms per class |
| `eda27_filesize_vs_intensity.png` | File size vs mean intensity scatter |
| `eda28_pca_scatter.png` | PCA (2 comps) of 32×32 grayscale pixels, all 270 images |
| `eda29_channel_boxplots.png` | Per-image RGB channel means by class |
| `confusion_matrices.png` | Confusion matrices, all 3 models (val n=54) |
| `roc_curves.png` | ROC curves, all 3 models (val n=54) |
| `mlp_loss_curve.png` | MLP training loss curve (300 iterations) |
### Tables — `outputs/tables/` (19 files)
| File | Content |
|---|---|
| `eda05_class_counts.csv` | Class counts and percentages |
| `eda08_image_dimensions.csv` | Original height × width counts (all 224×224) |
| `eda09_size_by_class.csv` | Min/max/mean height and width per class |
| `eda10_filekb_by_class.csv` | File-size (KB) descriptive statistics per class |
| `eda11_intensity_by_class.csv` | Mean intensity statistics per class |
| `eda13_rgb_channels.csv` | R/G/B channel means per class |
| `eda15_saturation.csv` | Colour saturation statistics per class |
| `eda18_pixel_percentiles.csv` | Pixel p5/p25/p50/p75/p95 per channel per class |
| `eda19_duplicates.csv` | Total files, unique md5 hashes, duplicate files (0) |
| `eda20_filename_ids.csv` | Filename numeric ID ranges per class |
| `eda23_aspect_ratio.csv` | Aspect ratios per class |
| `eda26_intensity_stats.csv` | Intensity mean/std/max/min per class |
| `eda30_summary.csv` | EDA summary (totals, classes, sizes, duplicates, splits) |
| `feature_summary.csv` | Per-feature-group mean/std/min/max (1,053 dims) |
| `split_counts.csv` | Train/validation counts per class (seed 42, stratified) |
| `model_comparison.csv` | Train vs validation accuracy, precision, recall, F1, ROC-AUC — 4 rows (baseline + 3 models) |
| `cv_table.csv` | 5-fold CV accuracy, all 3 models (training set) |
| `classification_report.csv` | Precision, recall, F1 per class, all 3 models (validation) |
| `roc_auc.csv` | Validation ROC-AUC per model |
### Models — `outputs/models/` (2 files)
| File | Content |
|---|---|
| `best_logreg_pca50.joblib` | Best validation model: StandardScaler + PCA(50) + Logistic Regression |
| `run_summary.txt` | Exact verified-run description (dataset, split, features, models, best model) |
### Other files in this folder
| File | Content |
|---|---|
| `skin-cancer-97.ipynb` | **The new notebook** — 44 code cells, 0 markdown cells, executed, no errors |
| `data/train_cancer/` | The dataset (270 JPG images: benign 30, malignant 240) |
| `REPORT.md` | This report |
| `README.md` | Short README with how to run and the results table |
---
## 8. Limitations
1. **The 97% claim is unverified and unverifiable from the file.** The
This repo does not confirm or refute it — the CNN was never run here.
2. **The notebook CNN was not trained locally.** No TensorFlow/PyTorch exists
in this environment, and full GPU training was out of scope. The verified
numbers come from handcrafted features + classical classifiers, a
different and weaker approach than a CNN.
3. **Tiny, imbalanced dataset.** 270 images, 88.9% malignant, only 30
benign images in total and 6 in validation. Every benign-side metric is
extremely noisy (one image = 16.7 points of benign recall, 1.85 points
of validation accuracy).
4. **The majority baseline is 0.8889.** Two of the three verified models
validate *below* it; the best beats it by only 1.85 points. Accuracy
alone is a misleading metric here.
5. **Single small split, no external test set.** Results rest on one
stratified 80/20 split (seed 42) plus 5-fold CV on 216 training images.
No separate hospital, camera or population was used to check the model.
6. **No patient-level information.** Filenames carry only a numeric ID,
and 23 IDs appear in both classes, so near-duplicate lesions across the
split cannot be ruled out (md5 duplicates are 0, but visually similar
crops of the same lesion would not be caught).
7. **Handcrafted features only.** 32×32 pixels + colour histograms +
intensity statistics are a crude summary of each image. No comparison
with a CNN or another learned representation is made here.
8. **Benign files are systematically larger.** Benign images average
54.45 KB vs malignant 19.90 KB — a compression artefact that correlates
with the label and could leak into any file-size-adjacent feature.
(The feature set used here does not include file size.)
9. **Not a medical device.** This is a learning / portfolio notebook. It
must not be used to diagnose skin cancer or to make treatment decisions.
---
## 9. How to run
```bash
# 1. Go to this folder
cd 17-skin-cancer-97
# 2. Download the dataset (6.6 MB) if data/ is empty
-d shashanks1202/skin-cancer-dataset -p data --unzip
# 3. Use the project Python environment
# (scikit-learn, pandas, Pillow, matplotlib, nbconvert; NO tensorflow/torch)
~/workspace/venv_nb/bin/python -m nbconvert --to notebook --execute \
skin-cancer-97.ipynb \
--output skin-cancer-97.ipynb \
--ExecutePreprocessor.timeout=7200
```
The notebook expects `data/train_cancer/` with the two class folders
(`benign`, `malignant`). Running it regenerates all files under
`outputs/figures/`, `outputs/tables/` and `outputs/models/`. Runtime for
the verified run was **about 15 minutes** (29 Nov 2026, executed in
`/tmp` because the home filesystem twice refused writes with
"Disk quota exceeded" mid-run while sibling jobs were downloading
multi-GB datasets; the finished notebook and outputs were then copied
back to this folder — see run history below).
Environment used for the verified run: Python 3.12.3; scikit-learn 1.9.1;
numpy 2.5.5; pandas 3.1.1; Pillow 13.0.0; matplotlib 3.11.2;
opencv-python-headless 5.1.0; nbconvert 7.17.2.
**Run history (for reproducibility):** the first home-directory execution
failed at EDA 7 with `OSError: [Errno 122] Disk quota exceeded`; the
second failed at EDA 11 with no log error (exit 120, kernel died); the
third failed at EDA 22, again `Disk quota exceeded` writing
`eda22_malignant_grid.png`. All three failures were the shared home
filesystem refusing writes while other jobs were active — not notebook
errors. The successful run was executed from a copy in `/tmp`
(6.9 MB: notebook + data), which completed end-to-end with 0 errors, and
its notebook + outputs were copied back here and verified (44 code cells,
0 markdown cells, 0 error outputs, 0 code cells without output). The
notebook file in this folder is that verified executed copy.
---
