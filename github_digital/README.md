# MIT-BIH Wavelet-SVM ECG Beat Classification

This project organizes the code for the paper experiment `基于小波变换与支持向量机的心电心拍分类方法研究`. It builds a reproducible baseline for ECG beat classification with discrete wavelet features, RR interval features, PCA, and an RBF-SVM classifier.

## What It Implements

- MIT-BIH Arrhythmia Database loading through `wfdb`.
- AAMI-style beat label mapping into `N`, `S`, `V`, `F`, and `Q`.
- R-peak-centered beat segmentation with a 256-sample window.
- `db4` 4-level DWT feature extraction: wavelet energy, statistics, entropy, and RR features.
- `StandardScaler + PCA + RBF-SVM` classification.
- Beat-based and record-based evaluation protocols.
- CSV, JSON, and Markdown result exports.

## Project Structure

```text
.
├── data/                         # Dataset notes; raw MIT-BIH files are not committed
├── docs/                         # Experiment protocol and reproducibility notes
├── output/experiment/            # Example generated experiment outputs
├── scripts/                      # Reproducible experiment code
├── tests/                        # Unit tests for mapping, features, and metrics
├── requirements.txt
└── README.md
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run Tests

```bash
python -m pytest
```

## Run the Experiment

The default command reads MIT-BIH records from PhysioNet via WFDB:

```bash
python scripts/mitbih_wavelet_svm_experiment.py --verbose
```

If you already downloaded MIT-BIH locally, point `--pn-dir` to the record directory:

```bash
python scripts/mitbih_wavelet_svm_experiment.py --pn-dir data/mitdb --verbose
```

Outputs are written to `output/experiment/` by default:

- `mitbih_wavelet_svm_results.json`
- `mitbih_wavelet_svm_experiment_summary.md`
- `dataset_distribution.csv`
- `beat-based_metrics.csv`
- `beat-based_confusion_matrix.csv`
- `record-based_metrics.csv`
- `record-based_confusion_matrix.csv`

## Smaller or Larger Runs

For quick smoke tests, reduce the class caps:

```bash
python scripts/mitbih_wavelet_svm_experiment.py \
  --records 100 101 106 200 217 \
  --max-train-per-class 100 \
  --max-test-per-class 60
```

For a fuller run, increase `--max-train-per-class` and `--max-test-per-class`. The SVM runtime grows quickly with sample count.

## GitHub Upload Checklist

```bash
git status
git add README.md requirements.txt .gitignore data/README.md docs/experiment_protocol.md scripts tests output/experiment
git commit -m "Add reproducible MIT-BIH wavelet SVM experiment"
git branch -M main
git remote add origin https://github.com/<your-user>/<your-repo>.git
git push -u origin main
```

Do not commit raw MIT-BIH dataset files. They are external data and are ignored by `.gitignore`.

## Citation and Data Credit

When using this project in reports or GitHub documentation, cite MIT-BIH Arrhythmia Database and PhysioNet/WFDB, and note that the included run is a compact reproducibility experiment rather than a clinical benchmark.
