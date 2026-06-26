"""Small MIT-BIH wavelet-PCA-SVM experiment.

The script is intentionally conservative: it uses the public MIT-BIH
Arrhythmia Database through WFDB, maps beat annotations to AAMI classes,
extracts DWT/RR features, fits PCA and an RBF-SVM on training data only,
and reports beat-based and record-based results.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pywt
from scipy.stats import kurtosis, skew
from sklearn.decomposition import PCA
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


LABELS = ["N", "S", "V", "F", "Q"]
LABEL_TO_INDEX = {label: i for i, label in enumerate(LABELS)}

AAMI_MAP = {
    "N": "N",
    "L": "N",
    "R": "N",
    "e": "N",
    "j": "N",
    "A": "S",
    "a": "S",
    "J": "S",
    "S": "S",
    "V": "V",
    "E": "V",
    "F": "F",
    "/": "Q",
    "f": "Q",
    "Q": "Q",
}

# A compact subset with MLII/Lead II coverage and all AAMI classes represented
# after including paced record 217 for Q. This is a small validation experiment,
# not a clinical benchmark.
DEFAULT_RECORDS = [
    "100",
    "101",
    "103",
    "105",
    "106",
    "108",
    "109",
    "111",
    "112",
    "113",
    "114",
    "115",
    "116",
    "118",
    "119",
    "200",
    "201",
    "202",
    "203",
    "205",
    "207",
    "208",
    "210",
    "212",
    "213",
    "214",
    "215",
    "217",
    "219",
    "221",
    "222",
    "223",
    "228",
    "230",
    "231",
    "232",
    "233",
    "234",
]

RECORD_TRAIN = [
    "101",
    "106",
    "108",
    "109",
    "112",
    "114",
    "115",
    "116",
    "118",
    "119",
    "201",
    "203",
    "205",
    "207",
    "208",
    "209",
    "215",
    "217",
    "220",
    "223",
    "230",
]
RECORD_TEST = [
    "100",
    "103",
    "105",
    "111",
    "113",
    "117",
    "121",
    "123",
    "200",
    "202",
    "210",
    "212",
    "213",
    "214",
    "219",
    "221",
    "222",
    "228",
    "231",
    "232",
    "233",
    "234",
]

WAVELET = "db4"
LEVEL = 4
PRE = 99
POST = 157
WINDOW = PRE + POST
STATS_PER_BAND = 8
RR_FEATURES = 5
FEATURE_DIM = (LEVEL + 1) * STATS_PER_BAND + RR_FEATURES


@dataclass
class Dataset:
    X: np.ndarray
    y: np.ndarray
    records: np.ndarray
    distribution: dict[str, int]
    record_summary: list[dict[str, object]]


def map_aami_symbol(symbol: str) -> str | None:
    return AAMI_MAP.get(symbol)


def entropy_from_values(values: np.ndarray) -> float:
    arr = np.asarray(values, dtype=float)
    energy = arr * arr
    total = float(np.sum(energy))
    if total <= 0:
        return 0.0
    p = energy / total
    p = p[p > 0]
    return float(-np.sum(p * np.log(p)))


def band_stats(values: np.ndarray) -> list[float]:
    arr = np.asarray(values, dtype=float)
    energy = float(np.sum(arr * arr))
    return [
        energy,
        float(np.mean(arr)),
        float(np.std(arr)),
        float(np.min(arr)),
        float(np.max(arr)),
        float(skew(arr, bias=False)) if arr.size > 2 else 0.0,
        float(kurtosis(arr, bias=False)) if arr.size > 3 else 0.0,
        entropy_from_values(arr),
    ]


def extract_dwt_rr_features(
    beat: np.ndarray,
    pre_rr: float,
    post_rr: float,
    local_mean_rr: float,
    wavelet: str = WAVELET,
    level: int = LEVEL,
) -> np.ndarray:
    beat = np.asarray(beat, dtype=float)
    beat = beat - np.median(beat)
    std = float(np.std(beat))
    if std > 1e-12:
        beat = beat / std

    coeffs = pywt.wavedec(beat, wavelet=wavelet, level=level, mode="symmetric")
    features: list[float] = []
    for coeff in coeffs:
        stats = band_stats(coeff)
        features.extend(stats)

    denom = local_mean_rr if local_mean_rr > 1e-12 else pre_rr
    if denom <= 1e-12:
        denom = 1.0
    features.extend(
        [
            float(pre_rr),
            float(post_rr),
            float(local_mean_rr),
            float(pre_rr / denom),
            float(post_rr / denom),
        ]
    )
    arr = np.asarray(features, dtype=float)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    return arr


def choose_lead(record) -> int | None:
    names = [str(name).upper().replace(" ", "") for name in record.sig_name]
    for target in ["MLII", "II", "LEADII"]:
        if target in names:
            return names.index(target)
    for idx, name in enumerate(names):
        if "MLII" in name or name.endswith("II"):
            return idx
    return None


def load_record_features(record_id: str, pn_dir: str = "mitdb") -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, object]]:
    try:
        import wfdb
    except ImportError as exc:
        raise RuntimeError("wfdb is required to load MIT-BIH records. Install dependencies with: pip install -r requirements.txt") from exc

    record = wfdb.rdrecord(record_id, pn_dir=pn_dir)
    ann = wfdb.rdann(record_id, "atr", pn_dir=pn_dir)
    ch = choose_lead(record)
    if ch is None:
        return np.empty((0, FEATURE_DIM)), np.empty((0,), dtype=str), np.empty((0,), dtype=str), {
            "record": record_id,
            "used": False,
            "reason": "no MLII/Lead II channel",
            "sig_name": list(record.sig_name),
        }

    signal = np.asarray(record.p_signal[:, ch], dtype=float)
    samples = np.asarray(ann.sample, dtype=int)
    symbols = list(ann.symbol)
    features = []
    labels = []
    for idx, (r_peak, sym) in enumerate(zip(samples, symbols)):
        label = map_aami_symbol(sym)
        if label is None:
            continue
        left = r_peak - PRE
        right = r_peak + POST
        if left < 0 or right > signal.size:
            continue
        prev_r = samples[idx - 1] if idx > 0 else r_peak
        next_r = samples[idx + 1] if idx + 1 < samples.size else r_peak
        rr_start = max(0, idx - 5)
        rr_stop = min(samples.size - 1, idx + 5)
        local_diffs = np.diff(samples[rr_start : rr_stop + 1])
        local_mean_rr = float(np.mean(local_diffs) / record.fs) if local_diffs.size else 0.0
        pre_rr = float((r_peak - prev_r) / record.fs) if idx > 0 else local_mean_rr
        post_rr = float((next_r - r_peak) / record.fs) if idx + 1 < samples.size else local_mean_rr
        beat = signal[left:right]
        features.append(extract_dwt_rr_features(beat, pre_rr, post_rr, local_mean_rr))
        labels.append(label)

    X = np.asarray(features, dtype=float) if features else np.empty((0, FEATURE_DIM))
    y = np.asarray(labels, dtype=str)
    records = np.asarray([record_id] * len(labels), dtype=str)
    summary = {
        "record": record_id,
        "used": True,
        "lead": record.sig_name[ch],
        "fs": float(record.fs),
        "beats": int(len(labels)),
        "class_counts": dict(Counter(labels)),
    }
    return X, y, records, summary


def build_dataset(records: list[str], pn_dir: str = "mitdb", verbose: bool = False) -> Dataset:
    X_parts = []
    y_parts = []
    rec_parts = []
    summaries = []
    for record_id in records:
        if verbose:
            print(f"loading record {record_id}...", flush=True)
        X, y, recs, summary = load_record_features(record_id, pn_dir=pn_dir)
        summaries.append(summary)
        if verbose:
            print(f"  {record_id}: {summary}", flush=True)
        if len(y):
            X_parts.append(X)
            y_parts.append(y)
            rec_parts.append(recs)
    if not X_parts:
        raise RuntimeError("No usable MIT-BIH beats were loaded.")
    X_all = np.vstack(X_parts)
    y_all = np.concatenate(y_parts)
    records_all = np.concatenate(rec_parts)
    distribution = {label: int(count) for label, count in Counter(y_all).items()}
    return Dataset(X=X_all, y=y_all, records=records_all, distribution=distribution, record_summary=summaries)


def stratified_cap_indices(y: np.ndarray, max_per_class: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    selected = []
    for label in LABELS:
        idx = np.flatnonzero(y == label)
        if idx.size == 0:
            continue
        if max_per_class and idx.size > max_per_class:
            idx = rng.choice(idx, size=max_per_class, replace=False)
        selected.extend(idx.tolist())
    selected = np.asarray(selected, dtype=int)
    rng.shuffle(selected)
    return selected


def make_pipeline(train_y: np.ndarray, pca_components: int | float, c_value: float, gamma: str | float) -> Pipeline:
    unique_count = len(set(train_y.tolist()))
    if isinstance(pca_components, int):
        pca_n = max(1, min(pca_components, unique_count and train_y.size - unique_count, FEATURE_DIM))
    else:
        pca_n = pca_components
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("pca", PCA(n_components=pca_n, random_state=42)),
            ("svm", SVC(kernel="rbf", C=c_value, gamma=gamma, class_weight="balanced")),
        ]
    )


def metrics_from_confusion(cm: np.ndarray, labels: list[str] = LABELS) -> tuple[dict[str, dict[str, float]], float]:
    total = int(np.sum(cm))
    acc = float(np.trace(cm) / total) if total else 0.0
    table = {}
    for i, label in enumerate(labels):
        tp = float(cm[i, i])
        fn = float(np.sum(cm[i, :]) - tp)
        fp = float(np.sum(cm[:, i]) - tp)
        tn = float(total - tp - fn - fp)
        se = tp / (tp + fn) if tp + fn > 0 else 0.0
        ppv = tp / (tp + fp) if tp + fp > 0 else 0.0
        sp = tn / (tn + fp) if tn + fp > 0 else 0.0
        f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn > 0 else 0.0
        support = int(np.sum(cm[i, :]))
        table[label] = {"Se": se, "+P": ppv, "Sp": sp, "F1": f1, "support": support}
    return table, acc


def run_split(
    name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    train_records: list[str],
    test_records: list[str],
    pca_components: int,
    max_train_per_class: int,
    max_test_per_class: int,
    seed: int,
) -> dict[str, object]:
    train_idx = stratified_cap_indices(y_train, max_train_per_class, seed)
    test_idx = stratified_cap_indices(y_test, max_test_per_class, seed + 1)
    Xtr, ytr = X_train[train_idx], y_train[train_idx]
    Xte, yte = X_test[test_idx], y_test[test_idx]

    pipe = make_pipeline(ytr, pca_components=pca_components, c_value=10.0, gamma="scale")
    pipe.fit(Xtr, ytr)
    pred = pipe.predict(Xte)
    cm = confusion_matrix(yte, pred, labels=LABELS)
    metrics, acc = metrics_from_confusion(cm, LABELS)
    pca = pipe.named_steps["pca"]
    explained = float(np.sum(pca.explained_variance_ratio_))
    return {
        "name": name,
        "train_size": int(len(ytr)),
        "test_size": int(len(yte)),
        "train_distribution": dict(Counter(ytr)),
        "test_distribution": dict(Counter(yte)),
        "train_records": train_records,
        "test_records": test_records,
        "feature_dim_before_pca": int(FEATURE_DIM),
        "pca_components": int(pca.n_components_),
        "pca_explained_variance_ratio_sum": explained,
        "svm": {"kernel": "rbf", "C": 10.0, "gamma": "scale", "class_weight": "balanced"},
        "confusion_matrix": cm.astype(int).tolist(),
        "metrics": metrics,
        "accuracy": acc,
    }


def run_experiment(
    output_dir: Path,
    records: list[str] | None = None,
    pn_dir: str = "mitdb",
    pca_components: int = 20,
    max_train_per_class: int = 1200,
    max_test_per_class: int = 800,
    seed: int = 42,
    verbose: bool = False,
) -> dict[str, object]:
    records = records or DEFAULT_RECORDS
    dataset = build_dataset(records, pn_dir=pn_dir, verbose=verbose)

    splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.3, random_state=seed)
    beat_train_idx, beat_test_idx = next(splitter.split(dataset.X, dataset.y))
    beat_result = run_split(
        "beat-based",
        dataset.X[beat_train_idx],
        dataset.y[beat_train_idx],
        dataset.X[beat_test_idx],
        dataset.y[beat_test_idx],
        train_records=sorted(set(dataset.records[beat_train_idx].tolist())),
        test_records=sorted(set(dataset.records[beat_test_idx].tolist())),
        pca_components=pca_components,
        max_train_per_class=max_train_per_class,
        max_test_per_class=max_test_per_class,
        seed=seed,
    )

    available = set(dataset.records.tolist())
    train_records = [r for r in RECORD_TRAIN if r in available]
    test_records = [r for r in RECORD_TEST if r in available]
    train_mask = np.isin(dataset.records, train_records)
    test_mask = np.isin(dataset.records, test_records)
    record_result = run_split(
        "record-based",
        dataset.X[train_mask],
        dataset.y[train_mask],
        dataset.X[test_mask],
        dataset.y[test_mask],
        train_records=train_records,
        test_records=test_records,
        pca_components=pca_components,
        max_train_per_class=max_train_per_class,
        max_test_per_class=max_test_per_class,
        seed=seed + 10,
    )

    summary = {
        "dataset": {
            "source": "MIT-BIH Arrhythmia Database via PhysioNet/WFDB",
            "pn_dir": pn_dir,
            "records_requested": records,
            "records_used": sorted(set(dataset.records.tolist())),
            "distribution": dataset.distribution,
            "record_summary": dataset.record_summary,
            "lead_rule": "Use MLII when available; otherwise use Lead II-like channel if present.",
            "window": {"pre_samples": PRE, "post_samples": POST, "length": WINDOW, "fs": 360},
            "aami_labels": LABELS,
        },
        "feature_extraction": {
            "wavelet": WAVELET,
            "level": LEVEL,
            "features_per_band": STATS_PER_BAND,
            "rr_features": RR_FEATURES,
            "feature_dim_before_pca": FEATURE_DIM,
        },
        "results": [beat_result, record_result],
        "note": "Small-scale validation experiment; capped stratified samples are used for SVM runtime and results are not clinical-performance conclusions.",
    }
    write_outputs(summary, output_dir)
    return summary


def write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def json_default(value):
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"Object of type {value.__class__.__name__} is not JSON serializable")


def write_outputs(summary: dict[str, object], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "mitbih_wavelet_svm_results.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=json_default), encoding="utf-8"
    )

    dist_rows = [{"class": label, "count": summary["dataset"]["distribution"].get(label, 0)} for label in LABELS]
    write_csv(output_dir / "dataset_distribution.csv", dist_rows, ["class", "count"])

    for result in summary["results"]:
        name = result["name"]
        metric_rows = []
        for label in LABELS:
            row = {"class": label}
            row.update(result["metrics"][label])
            metric_rows.append(row)
        write_csv(output_dir / f"{name}_metrics.csv", metric_rows, ["class", "Se", "+P", "Sp", "F1", "support"])

        cm_rows = []
        cm = np.asarray(result["confusion_matrix"], dtype=int)
        for i, true_label in enumerate(LABELS):
            row = {"true": true_label}
            row.update({pred_label: int(cm[i, j]) for j, pred_label in enumerate(LABELS)})
            cm_rows.append(row)
        write_csv(output_dir / f"{name}_confusion_matrix.csv", cm_rows, ["true"] + LABELS)

    write_markdown_summary(summary, output_dir / "mitbih_wavelet_svm_experiment_summary.md")


def fmt_pct(x: float) -> str:
    return f"{100 * x:.2f}%"


def write_markdown_summary(summary: dict[str, object], path: Path) -> None:
    lines = [
        "# MIT-BIH 小型实验结果摘要",
        "",
        summary["note"],
        "",
        "## 数据分布",
        "",
        "| 类别 | 数量 |",
        "| --- | ---: |",
    ]
    for label in LABELS:
        lines.append(f"| {label} | {summary['dataset']['distribution'].get(label, 0)} |")
    lines.extend(["", "## 特征与模型", ""])
    feat = summary["feature_extraction"]
    lines.extend(
        [
            f"- DWT: {feat['wavelet']} 小波，{feat['level']} 层分解。",
            f"- PCA前特征维度: {feat['feature_dim_before_pca']}。",
            "- 模型: StandardScaler + PCA + RBF-SVM，class_weight='balanced'。",
            "",
        ]
    )
    for result in summary["results"]:
        lines.extend(
            [
                f"## {result['name']} 结果",
                "",
                f"- 训练样本: {result['train_size']}；测试样本: {result['test_size']}。",
                f"- PCA维度: {result['pca_components']}；累计解释方差: {result['pca_explained_variance_ratio_sum']:.4f}。",
                f"- SVM参数: kernel=rbf, C=10.0, gamma=scale, class_weight=balanced。",
                f"- Acc: {fmt_pct(result['accuracy'])}。",
                "",
                "| 类别 | Se | +P | Sp | F1 | support |",
                "| --- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for label in LABELS:
            m = result["metrics"][label]
            lines.append(
                f"| {label} | {fmt_pct(m['Se'])} | {fmt_pct(m['+P'])} | {fmt_pct(m['Sp'])} | {fmt_pct(m['F1'])} | {m['support']} |"
            )
        lines.extend(["", "混淆矩阵（行=真实类别，列=预测类别）：", "", "| true/pred | " + " | ".join(LABELS) + " |", "| --- | " + " | ".join(["---:"] * len(LABELS)) + " |"])
        cm = np.asarray(result["confusion_matrix"], dtype=int)
        for i, label in enumerate(LABELS):
            lines.append("| " + label + " | " + " | ".join(str(int(x)) for x in cm[i]) + " |")
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("output/experiment"))
    parser.add_argument("--pn-dir", default="mitdb", help="WFDB pn_dir or local MIT-BIH record directory")
    parser.add_argument("--pca-components", type=int, default=20)
    parser.add_argument("--max-train-per-class", type=int, default=1200)
    parser.add_argument("--max-test-per-class", type=int, default=800)
    parser.add_argument("--records", nargs="*", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = run_experiment(
        output_dir=args.output_dir,
        records=args.records,
        pn_dir=args.pn_dir,
        pca_components=args.pca_components,
        max_train_per_class=args.max_train_per_class,
        max_test_per_class=args.max_test_per_class,
        seed=args.seed,
        verbose=args.verbose,
    )
    print(json.dumps({"output_dir": str(args.output_dir), "results": summary["results"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
