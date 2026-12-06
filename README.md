# Pneumonia Detection from Pediatric Chest X-Rays

[![Open results in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/shaheerkhalid04/pneumonia-detection-cxr/blob/main/results.ipynb)

Classifies pediatric chest X-rays as NORMAL or PNEUMONIA with three models:
logistic regression, a small CNN from scratch and a fine-tuned DenseNet121.

The Colab badge opens `results.ipynb`, which only displays the saved results (no GPU or dataset needed). The full retrain in `run_all.ipynb` took about 2 h 51 min on Kaggle (2x Tesla T4) and is not meant for a one-hour Colab session.

Authors: Shaheer Khalid (271123226), [@shaheerkhalid04](https://github.com/shaheerkhalid04) and Rameen Zafar (271122609), [@Rameen-271122609](https://github.com/Rameen-271122609)

## Headline results (test set, thresholds chosen on CV)

| Model | Precision | Recall | F1 |
|---|---|---|---|
| Logistic regression | 93.02% | 97.97% | 95.43% |
| Small CNN | 95.57% | 97.97% | 96.75% |
| DenseNet121 | 96.46% | 98.12% | 97.28% |

- [results.ipynb](results.ipynb): all saved tables, plots and misclassified
  X-rays in one place (it trains nothing).

This is a course project, not a diagnostic tool.

## Status

| Stage | Content | State |
|---|---|---|
| 0 | Project setup, seeds | done |
| 1 | Data audit (patient IDs, duplicates) | done |
| 2 | Patient-level split and input pipeline | done |
| 3 | Logistic regression | done (Kaggle GPU run) |
| 4 | Small CNN | done (Kaggle GPU run) |
| 5 | DenseNet121 | done (Kaggle GPU run) |
| 6 | Evaluation and error analysis | done (local run on the Kaggle models) |
| 7 | Final write-up | done |

## Layout

    src/config.py      settings, decision rules, path discovery
    src/seed.py        random seeds and environment report
    src/data/          audit, split, input pipeline
    src/models/        model definitions
    src/training/      training, learning curves, diagnosis
    src/evaluation/    thresholds, metrics, error analysis
    tests/             smoke tests
    run_all.ipynb      runs everything and shows results
    results.ipynb      displays the saved results of the final run
    outputs/kaggle_v4  files of the final run (models, tables, figures)

## Getting the data

Dataset: https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia

- **Local:** sign in to Kaggle, click Download and extract into `data/`.
  Any folder depth below `data/` works. To keep it elsewhere, set
  `CXR_DATA_ROOT` to the folder containing `train/`, `val/` and `test/`.
- **Kaggle:** use *Add Input* on the notebook and pick the dataset.

## Running locally (smoke tests)

    py -3.12 -m venv .venv
    .venv\Scripts\python.exe -m pip install -r requirements.txt
    .venv\Scripts\python.exe -m tests.smoke_stage0
    .venv\Scripts\python.exe -m tests.smoke_stage1
    .venv\Scripts\python.exe -m src.data.audit      # needs the dataset
    .venv\Scripts\python.exe -m tests.smoke_stage2
    .venv\Scripts\python.exe -m src.data.split      # loads src/data/splits.csv
    .venv\Scripts\python.exe -m tests.smoke_stage3
    .venv\Scripts\python.exe -m tests.smoke_stage4
    .venv\Scripts\python.exe -m tests.smoke_stage5
    .venv\Scripts\python.exe -m tests.smoke_stage6
    .venv\Scripts\python.exe -m src.make_kaggle_zip  # builds kaggle_upload/cxr_src.zip

## Running on Kaggle (full training)

1. Run `python -m src.make_kaggle_zip` and upload `kaggle_upload/cxr_src.zip`
   as a **private** Kaggle dataset. Repeat (new version) whenever `src/` changes.
2. Create a notebook from `run_all.ipynb` (File > Import Notebook).
3. Add Input: your `cxr_src` dataset and the chest X-ray dataset.
4. Settings > Accelerator > GPU, and turn Internet on (ImageNet weights).
   Then Run All.
5. Download `outputs.zip` from the notebook's output and extract it into a
   new folder under `outputs/`.

A full run of Stages 1-6 took about 2 h 51 min on Kaggle (2x Tesla T4).

## Data audit findings

Produced by `python -m src.data.audit` (details in `outputs/kaggle_v4/audit/`).

- 5,856 images in the pooled folders (the dataset page says 5,863). The nested
  `chest_xray/chest_xray` copy in the archive is identical and is not used.
- 34 exact duplicate pairs; 32 extra copies dropped, leaving 5,824 images
  (4,245 pneumonia, 1,579 normal) in 3,117 groups. The largest group has 31.
- No near duplicates met the thresholds, and no duplicates had conflicting
  labels. The closest non-identical pair had correlation 0.955. Cropped, shifted
  or rotated copies could still be missed.

**Patient IDs are inferred from filenames and are not reliable:**

- `person` numbers appear to be counted separately for bacteria and virus
  files: images sharing a number across subtypes look no more alike than random
  pairs. We still merge them, which can only over-group.
- 170 numbers occur in more than one original folder, but never within the same
  subtype.
- `IM-` and `NORMAL2-IM-` are treated as separate series (328 numbers occur in
  both, with no extra similarity). Same-number images within a series are only
  modestly more alike than random pairs.
- One pair of identical images carries two different IDs
  (`NORMAL2-IM-0095` and `NORMAL2-IM-0096`).
- So some children may still be spread across sets, mainly among NORMAL images.

**Shortcut risk:** image dimensions alone predict the class (ROC AUC for
pneumonia: height 0.085, width 0.111, aspect ratio 0.841; 0.5 would mean no
information). Preprocessing must not hand this cue to the models.

## Split and preprocessing

The split is stored in `src/data/splits.csv` and loaded by every later run.
It keeps each group (patient ID or duplicate) in one set and is stratified by
class.

| Set | Normal | Pneumonia | Images | Groups |
|---|---|---|---|---|
| train | 1,106 | 2,969 | 4,075 | 2,181 |
| CV | 236 | 637 | 873 | 467 |
| test | 237 | 639 | 876 | 469 |

Class weights from the training set: normal 1.842, pneumonia 0.686.

Images are center-cropped toward width/height 1.25, cutting at most 25% of the
width, resized to a square (antialiased), and then given each model's preprocessing: 64x64 for logistic
regression, 150x150 for the CNN, 224x224 with `densenet.preprocess_input` for
DenseNet121.

**Why the 25% cap:** an uncapped 1.25 crop removes the shape cue entirely but
cut most of the lungs out of the widest images. With the cap, image shape alone
still carries some information (ROC AUC about 0.60 on train + CV, down from 0.838),
and 22.2% of pneumonia and 1.3% of normal images stay wider than 1.25.

## Training and diagnosis

Errors are measured at a 0.5 threshold. Balanced error is the mean of the error
on normal and on pneumonia images, and the diagnosis rules apply to it. Loss
curves show class-weighted cross-entropy without the L2 penalty, computed the
same way for train and CV. Early stopping and L2 strength are chosen on CV.

- **Logistic regression:** "before" uses L2 = 1e-4. L2 is then swept from 1e-5
  to 1 and the lowest CV balanced error is "after". Learning curves use nested
  subsets of 10-100% of the training patient groups.

- **Small CNN:** the baseline has no regularization. If it shows high variance,
  augmentation, then dropout 0.4, then L2 1e-4 are added. If it shows high bias,
  a wider and a deeper network are tried. The lowest CV balanced error wins.
  Augmentation: rotation up to 10 degrees, shifts 5%, zoom and contrast 10%,
  no flips.

- **DenseNet121:** phase 1 trains only the sigmoid head (Adam 1e-3); phase 2
  unfreezes the last dense block (`conv5`) at 1e-5. BatchNorm layers stay frozen
  and in inference mode. Remedies as for the CNN; for high bias, `conv4` is
  unfrozen too.

## Training results (train and CV)

Full run on Kaggle (2x Tesla T4, Python 3.13.16, TensorFlow 2.21.0, Keras
3.13.2), errors at a 0.5 threshold. The files of the final run, which trains
all three models and evaluates them in one session, are in `outputs/kaggle_v4/`.
The full pipeline was run twice on Kaggle with the same seed; the
training results of the two runs were identical (see Reproducibility).

### Logistic regression

| | L2 | Train error | CV error | Train balanced | CV balanced | Diagnosis |
|---|---|---|---|---|---|---|
| before | 1e-4 | 9.15% | 9.74% | 6.88% | 8.27% | high bias |
| after | 1e-3 | 9.18% | 9.74% | 6.89% | 8.27% | high bias |

- L2 from 1e-5 to 1e-3 gave the same CV balanced error (the tie rule picked
  1e-3); stronger L2 made it worse. Regularization cannot fix the high bias.
- L2 = 0.1 and 1 were still improving near the 100-epoch limit.
- Learning curve: CV balanced error fell from 15.6% (430 images) to 8.3%
  (4,075). Each point uses early stopping on CV, so the subsets train for
  different numbers of steps and the training line is not a pure data-size effect.

### Small CNN

| Train error | CV error | Train balanced | CV balanced | CV missed pneumonia | CV false alarms | Diagnosis |
|---|---|---|---|---|---|---|
| 4.07% | 5.15% | 3.22% | 5.40% | 4.87% | 5.93% | neither: within target and gap |

- Training balanced error is within the 5% target and the gap (2.18 points) is
  under 3, so by the rules fixed in advance no remedy was applied: "before" and
  "after" are the same model. CV balanced error is still slightly above 5%.
- Best epoch 29 of 37 (early stopping). The loss curves drift apart in later
  epochs and CV loss is noisy.
- Learning curve, CV balanced error: 13.57% (430 images), 8.78% (1,036), 8.24%
  (2,101), 5.44% (3,058), 5.40% (4,075). It barely moved over the last step. At
  1,036 images the gap was above 3 points.

### DenseNet121

| Weights | Train balanced | CV balanced |
|---|---|---|
| head only (base frozen) | 3.88% | 4.21% |
| after fine-tuning `conv5` | 0.45% | 3.00% |

After fine-tuning: train error 0.61%, CV error 3.21%, CV missed pneumonia
3.45%, CV false alarms 2.54%.

- Diagnosis: neither. Training balanced error is within the 5% target and the
  gap (2.55 points) is under 3, so no remedy was applied: "before" and "after"
  are the same model. The gap is not far below the limit.
- Learning curve (training images / train balanced / CV balanced): 10%: 0.62% /
  6.66%; 25%: 0.33% / 5.85%; 50%: 0.55% / 4.66%; 75%: 0.52% / 3.29%; 100%:
  0.45% / 3.00%. The gap was above 3 points up to the 50% subset and CV error
  was still falling slightly at the end, so more data might still help.
- Loss curves: the head phase used all 30 allowed epochs (CV loss had nearly
  levelled off). Fine-tuning ran 18 epochs; epoch 42 of 48 was restored. After
  unfreezing, training loss kept falling while CV loss stayed roughly between
  0.08 and 0.12, a sign of some overfitting that early stopping limits.

## Test results

Command: `python -m src.evaluation.run_evaluation --models-dir outputs/kaggle_v4`
(run by the last cells of `run_all.ipynb` on Kaggle). The saved models' CV
predictions were recomputed and differed from the training-time ones by at most
3.0e-8. The same evaluation, run earlier on a local CPU (TensorFlow 2.19.0,
Keras 3.10.0) on the models of the first full run, gave the same confusion
matrices and metrics (CV drift at most 5.1e-6); loading models saved by the
newer Keras there needed one compatibility step (the empty `quantization_config`
entries are removed).

**Threshold rule:** the highest threshold with CV recall of at least 98%. It was
applied to CV only, and the test set was used only after the thresholds were saved.

Test set: 876 images, 639 pneumonia and 237 normal.

| Model | Threshold | Precision | Recall | F1 | TN | FP | FN | TP |
|---|---|---|---|---|---|---|---|---|
| Logistic regression | 0.091 | 93.02% | 97.97% | 95.43% | 190 | 47 | 13 | 626 |
| Small CNN | 0.233 | 95.57% | 97.97% | 96.75% | 208 | 29 | 13 | 626 |
| DenseNet121 | 0.177 | 96.46% | 98.12% | 97.28% | 214 | 23 | 12 | 627 |

- CV recall was 98.12% for all three. On test, logistic regression and the CNN
  came out marginally below 98%; a threshold chosen on CV does not guarantee it.
- At these thresholds recall is nearly equal, so the models differ mainly in
  false alarms (normal images flagged): 19.8%, 12.2% and 9.7%.
- The CNN and DenseNet121 are close (6 false alarms and 1 miss apart). We have
  not tested whether that difference is statistically significant.

### Error analysis

Galleries and file lists are in `outputs/kaggle_v4/evaluation/`
(`false_negatives_*` and `false_positives_*`, most confident mistakes first).

| Recall by pneumonia subtype | Bacteria (422) | Virus (217) |
|---|---|---|
| Logistic regression | 99.29% | 95.39% |
| Small CNN | 98.82% | 96.31% |
| DenseNet121 | 99.05% | 96.31% |

- All three miss viral pneumonia more often than bacterial.
- False alarms by normal filename series (`IM` 103 images, `NORMAL2-IM` 134):
  logistic regression 16 and 31, CNN 6 and 23, DenseNet121 5 and 18. We do not
  know why the `NORMAL2-IM` series is flagged more often.
- 2 pneumonia images and 14 normal images are wrong in all three models.
- Some DenseNet121 mistakes are confident (probability 0.001 for a missed case,
  0.997 for a false alarm), so moving the threshold would not fix them. They are
  worth showing to someone who can read X-rays; we cannot judge the labels.

### Limits

- One dataset of pediatric images; no external test set.
- Patient IDs are inferred from filenames, so some leakage between sets cannot
  be ruled out (see the audit).
- Image shape still carries some class information after cropping.
- DenseNet121 was trained fully twice, with identical results; no confidence intervals were computed.

## Reproducibility

One seed (42) covers Python, NumPy and TensorFlow, and TensorFlow deterministic
ops are enabled. The full pipeline was run twice on Kaggle (same seed and
hardware): the CV predictions, histories, learning curves and results of all
three models were byte-identical, and the test confusion matrices matched.
CPU and GPU runs, or different TensorFlow versions, can differ slightly (test
probabilities differed by at most 4.9e-6 between the CPU and GPU evaluations).

## Decision rules (fixed before training)

- High bias: training balanced error above 5%.
- High variance: CV minus training balanced error above 3 percentage points.
- Threshold: the highest one that keeps CV recall at or above 98%.
- The test set is used only for the final evaluation.

The 5%, 3-point and 98% values are our own choices, not clinical standards.

## References and adapted code

- Kermany, D. S. et al. (2018). Identifying medical diagnoses and treatable
  diseases by image-based deep learning. *Cell*, 172(5), 1122-1131.
- Rajpurkar, P. et al. (2017). CheXNet: radiologist-level pneumonia detection on
  chest X-rays with deep learning. arXiv:1711.05225.

- Huang, G., Liu, Z., van der Maaten, L. & Weinberger, K. Q. (2017). Densely
  connected convolutional networks. *CVPR*.

Adapted code: the two-phase fine-tuning recipe in `src/models/densenet.py`
follows the Keras guide "Transfer learning & fine-tuning",
https://keras.io/guides/transfer_learning/. The file cites it too.
