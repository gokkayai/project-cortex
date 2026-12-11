# Learning notes

## 1. Explore one continuous recording

The acquisition script reads the named ARFF member of the UCI ZIP archive and checks its SHA-256 digest. The DataFrame index preserves acquisition order. We use row indices because the file supplies no individual timestamps.

There are 8,257 open and 6,723 closed observations, with no missing values. In the first 8,988 rows, the label changes just 13 times. Consecutive labels agree about 99.86% of the time. For independent labels with closed-eye prevalence p the expected agreement would be p² + (1−p)², about 52.5%. A random split can place almost identical moments on both sides.

The channel table reports extrema and lag-one Pearson and rank correlations. For AF3 the correlations are 0.56 and 0.97, respectively. A few large excursions can dominate amplitude-based correlation. The plot trims only the visible vertical range. All observations remain in the data.

Before proceeding, explain why 14,980 rows from one short recording provide much less information about new participants than 14,980 independent recordings would.

## Experiment plan recorded before model fitting

Use the first 60% for development training, the next 20% for development assessment and the final 20% for the chronological test. The last quarter of the development training block contains only closed eyes. Use the first half of each temporal training block for inner fitting and the second half for inner validation, and report class support. Keep the assessment and test separate. Select kernel settings by balanced accuracy. Fit amplitude clipping bounds (0.5th and 99.5th percentiles) and standardization on each fit partition to limit the influence of extreme readings.

Hypotheses: nonlinear boundaries improve balanced accuracy, extra channels and observations help with diminishing returns, and random splitting gives higher scores because nearby observations share state and signal. Compare predeclared gaps of 0, 128 and 640 samples before the same final block. A gap changes the available training history, so include a same-size recent-history control. These are exploratory within-recording comparisons.
