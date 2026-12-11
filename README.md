# Project CORTEX

CORTEX investigates how linear and nonlinear classifiers decode eye state from EEG, and how the evaluation protocol changes the apparent performance. It is a preparatory experiment for ENIGMA, a future project on personal cognitive modeling.

## Getting started

Use CPython 3.14 and run the following from the repository root.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m experiments.prepare_data
jupyter notebook notebooks/01_exploration.ipynb
```

The acquisition script verifies the original file against a SHA-256 digest. The executed notebook and figures are included for readers who want to inspect the analysis directly.

## Repository layout

| Directory | Contents |
| --- | --- |
| data | Acquisition instructions and local UCI file |
| notebooks | Executed exploration and model analysis |
| src | Data loading and shared experimental code |
| experiments | Reproducible command-line experiments |
| results | Measured tables and figures |
| docs | Learning notes and research report |

## Data

Oliver Roesler's 117-second UCI EEG Eye State recording contains 14,980 ordered observations, 14 channels and video-derived labels. Rows share a participant and session. [Dataset and license](https://doi.org/10.24432/C57G7J)

Run `python -m experiments.linear` to regenerate the development baseline comparison. The executed linear-model notebook includes the objectives and confusion matrices.

Run `python -m experiments.kernels` after the linear experiment to reproduce the chronological kernel search, comparison table and figure. The kernel notebook shows every candidate score.

Run `python -m experiments.features` to compare nested training-ranked and random channel subsets. Exact channel names, seeds, confusion counts, timings and scores are recorded in `results/features.csv`.

Run `python -m experiments.samples` for the chronological learning curves and measured fit and prediction times. The development assessment rows are identical at every training fraction.

Run `python -m experiments.temporal` for the final random, chronological and gap comparisons, including a timestamp-only diagnostic. Run `python -m unittest discover -s tests` for boundary and preprocessing checks.
