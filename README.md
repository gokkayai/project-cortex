# Project CORTEX

**How much of EEG eye-state classification survives a forward-in-time test?** An RBF SVM scored **92.20% balanced accuracy** on randomly withheld readings and **55.13%** on the final chronological block. Logistic regression reached **58.99%** on that block. Copying the eye state of the nearest training timestamp scored **99.87%** on the random test using no EEG values. These results concern one participant in one 117-second recording. [Research report](docs/research_report.md) · [Learning notes](docs/learning_notes.md)

![Balanced accuracy on random and chronological splits and on matched training histories](results/temporal.png)

## Experiment

CORTEX compares a majority baseline, logistic regression, a linear SVM and polynomial and RBF kernel SVMs on UCI EEG Eye State. It is a preparatory experiment for ENIGMA, a future study of personal cognitive modeling. The outcome here is eye state labeled from video. [Dataset and license](https://doi.org/10.24432/C57G7J)

- **Development.** The first 60% of the recording supplies training rows and the next 20% supplies assessment rows. Hyperparameter selection uses an inner chronological split. Each pipeline learns clipping and standardization from its own training rows.
- **Channel and sample studies.** Four classifiers share identical channel subsets and training prefixes. At eight channels RBF balanced accuracy varied from 40.4% to 56.7% across subsets. All four models scored lower at the full training prefix than at 10% on the fixed development assessment. [Channel results](results/features.csv) · [Learning curves](results/samples.csv)
- **Final evaluation.** A stratified random 80/20 split measures interpolation. A chronological 80/20 split measures prediction of a later segment. Gaps of 128 and 640 samples test sensitivity to recent observations, with equal-size no-gap controls. All five model families were evaluated. [Measured metrics and confusion counts](results/temporal.csv) · [Class support and temporal distances](results/split_audit.csv)

## Reproduce the study

The measured run used CPython 3.14.10 on x86-64 Linux. The following commands use a POSIX shell and run from a fresh clone. Pinned dependencies and a checksum for the original ARFF file are included. A CPU is sufficient.

```bash
git clone https://github.com/gokkayai/project-cortex.git
cd project-cortex
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1
python -m experiments.prepare_data
python -m unittest discover -s tests
jupyter nbconvert --to notebook --execute --inplace notebooks/01_exploration.ipynb
python -m experiments.linear
python -m experiments.kernels
python -m experiments.features
python -m experiments.samples
python -m experiments.temporal
```

For offline preparation, pass the downloaded UCI ZIP path to `python -m experiments.prepare_data`. Each experiment writes its tables and plots to `results/`. Run the linear comparison before the kernels because the kernel figure includes the linear scores. Fit and inference times depend on the machine. The CSVs give seconds per fit and per 2,996-row prediction batch.

To explore the analysis interactively, run `jupyter notebook notebooks` from the activated environment. Run notebooks 01, 02 and 03 in order. The latter two rerun the same experiments as the linear and kernel commands. All three notebooks include saved outputs.

## Repository layout

| Path | Contents |
| --- | --- |
| [data](data) | Acquisition instructions. Raw data are downloaded locally. |
| [notebooks](notebooks) | Executed exploration, linear models and kernel methods notebooks |
| [src](src) | Data loader, preprocessing, estimators and evaluation functions |
| [experiments](experiments) | Dataset acquisition and five modeling experiments |
| [results](results) | Model metrics, tuning grids, class support, timings and figures |
| [tests](tests) | Split, training-only clipping and temporal-neighbor regression checks |
| [docs](docs) | Research report and milestone-by-milestone learning notes |
