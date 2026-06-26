# Experiment Protocol

This repository implements the experiment described in the paper `基于小波变换与支持向量机的心电心拍分类方法研究`.

## Dataset

- Source: MIT-BIH Arrhythmia Database through WFDB/PhysioNet.
- Lead rule: use MLII when available; otherwise use a Lead II-like channel.
- Beat window: 99 samples before the annotated R peak and 157 samples after it, for a 256-sample segment at 360 Hz.
- Label space: AAMI-style `N`, `S`, `V`, `F`, `Q` classes.

## Feature Extraction

For each segmented beat:

- Normalize the beat by median removal and standard deviation scaling.
- Apply 4-level discrete wavelet decomposition with `db4`.
- For each wavelet band, compute energy, mean, standard deviation, minimum, maximum, skewness, kurtosis, and wavelet entropy.
- Append RR interval features: previous RR, next RR, local mean RR, previous/local ratio, and next/local ratio.

The resulting feature vector has 45 dimensions before PCA.

## Classifier

The classifier is a scikit-learn pipeline:

1. `StandardScaler`
2. `PCA`
3. RBF-kernel `SVC` with `class_weight="balanced"`

The default compact run uses `C=10`, `gamma="scale"`, and 20 PCA components where allowed by the split.

## Evaluation

Two protocols are reported:

- `beat-based`: stratified random beat split, useful as a high-performing reference but vulnerable to same-patient leakage.
- `record-based`: patient-independent split using fixed train/test record groups, closer to unknown-patient generalization.

Metrics include accuracy, sensitivity (`Se`), positive predictivity (`+P`), specificity (`Sp`), F1, support, and confusion matrices.

## Reproducibility Note

The default command caps samples per class to keep SVM runtime practical on a laptop. For a larger run, increase `--max-train-per-class` and `--max-test-per-class`, or adapt the record list with `--records`.
