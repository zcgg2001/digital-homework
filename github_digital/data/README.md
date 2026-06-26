# Data

This project uses the MIT-BIH Arrhythmia Database. The experiment script reads records through `wfdb`.

Default online source:

```bash
python scripts/mitbih_wavelet_svm_experiment.py --pn-dir mitdb
```

For offline use, download the MIT-BIH records with WFDB/PhysioNet tools, place them in a local directory such as `data/mitdb/`, then run:

```bash
python scripts/mitbih_wavelet_svm_experiment.py --pn-dir data/mitdb
```

Raw MIT-BIH files are intentionally ignored by Git because they are external dataset files. Cite the original MIT-BIH/PhysioNet sources when publishing results.
