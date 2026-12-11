# How well does EEG eye-state decoding carry forward in time?

## Abstract

An RBF support vector machine achieved 92.20% balanced accuracy on randomly withheld observations from one 117-second EEG recording. When trained on the first 80% and evaluated on the last 20%, it achieved 55.13%. Logistic regression reached 58.99% on the same chronological test. Under random splitting, assigning each test observation the eye state of the nearest training timestamp achieved 99.87% without using EEG. Thus much of the apparent ease of the random-split task can be explained by the recording order and persistence of eye state. The size of that contribution to any individual EEG classifier remains uncertain.

## Introduction

A model can be asked to fill in missing observations from a recording or to predict a later period. Randomly withholding individual readings approximates the first task. A future personal modeling study such as ENIGMA would often face the second. Eye state provides an observable, time-varying target with which to examine that distinction before attempting to interpret latent cognitive states.

## Research questions and hypotheses

1. **Nonlinearity.** Do interactions or local neighborhoods improve classification over a linear decision boundary? We expected higher balanced accuracy for kernels.
2. **Channel count.** Do extra channels provide complementary information? We expected gains to diminish as correlated channels were added.
3. **Training size.** Which models benefit from longer training histories, and at what cost? We expected more observations generally to help.
4. **Evaluation order.** Does random splitting yield higher scores than predicting the final block? We expected random interleaving to favor nearby, similar observations.
5. **Temporal proximity.** How much label information is available from time alone, and what happens when recent training rows are removed? A large timestamp-only score on the random test would support the proximity explanation. The gap experiments assess its sensitivity to the training history.

## Dataset description

The UCI EEG Eye State dataset contains 14 channels recorded simultaneously in one participant. Labels came from video inspection, with 0 indicating open eyes and 1 closed eyes. The unmodified file contains 14,980 ordered rows, 8,257 open and 6,723 closed, with no missing values. Across the entire recording the label changes just 23 times. [UCI dataset](https://doi.org/10.24432/C57G7J)

In the first 60%, lag-one rank correlations range from 0.83 to 0.97 across channels. On AF4 a maximum of 715,897 lies far above the median of 4,356.41. Such extremes make unbounded scaling sensitive to a few observations. The figure limits the visible amplitude range and preserves row order. [Channel statistics](../results/channel_summary.csv)

![Three EEG channels over the first 8,988 samples, with the observed eye state underneath](../results/signals.png)

## Mathematical background

For signed labels $t_i\in\{-1,1\}$, let $s_i=w^T x_i+b$ on clipped, standardized channels. Regularized logistic regression minimizes a weight penalty plus the sum of $\log(1+\exp(-t_i s_i))$. Its estimate for a closed eye is $1/(1+e^{-s_i})$. The linear SVM here uses squared hinge loss $[\max(0,1-t_i s_i)]^2$ with an L2 penalty. A correctly classified sample inside the margin still incurs hinge loss. Both classify using the sign of the score. [Linear models](https://scikit-learn.org/stable/modules/linear_model.html)

A kernel evaluates the inner product of two implicitly transformed observations. The polynomial kernel $(1+\gamma x^Tz)^d$ represents channel interactions. The RBF kernel $\exp(-\gamma\|x-z\|^2)$ gives more weight to nearby observations. The SVM score sums weighted similarities to support vectors. Increasing C penalizes training violations more heavily, while increasing RBF gamma makes similarity decay more quickly with distance. [Support vector machines](https://scikit-learn.org/stable/modules/svm.html)

Balanced accuracy (BA) averages recall for open and closed eyes. A classifier that always predicts one state scores 50% BA when both states occur. Macro F1 averages the two class-specific F1 scores and therefore also responds to precision. We report both because the class mix changes substantially through the recording.

## Experimental methodology

- **Development.** Train on the first 8,988 rows and assess on the next 2,996. For tuning, use the earlier half of the training block for fitting and the later half for validation. A narrower trailing quarter contained only closed eyes. This class-support check preceded model fitting. [Protocol notes](learning_notes.md)
- **Estimation.** Compare a training-majority rule, logistic regression, a linear SVM and two kernel SVMs. Each learned model fits per-channel 0.5th and 99.5th percentile clipping bounds, then the mean and standard deviation, on its fit partition. Retain all rows and use the default classification thresholds. For kernels search C in {1, 4}, gamma in {0.25/14, 1/14}, and polynomial degree in {2, 3}. Select by inner-validation BA, then refit. [Candidate scores](../results/kernel_search.csv)
- **Sensitivity studies.** Use four fixed-setting models, C=1, gamma=1/k for k channels and degree 2 for the polynomial. Compare nested 2-, 4- and 8-channel subsets from one training-only rank ordering and three seeded random orderings, plus all 14. Separately fit all channels on the earliest 10%, 25%, 50%, 75% and 100% of the development training block. Hold the assessment rows fixed throughout.
- **Final protocols.** Use 11,984 training rows and 2,996 test rows for both the stratified random and chronological comparisons. Use stratified random inner validation only for the random protocol. Use forward inner validation for all chronological fits, inserting the same prescribed gap at inner and outer boundaries. Compare gaps of 128 and 640 samples to no-gap controls that drop the same number of earliest training rows. Each protocol fits its own models. Test scores determine no hyperparameters. [Split audit](../results/split_audit.csv) · [Final searches](../results/temporal_search.csv)
- **Cost.** Measure one complete pipeline fit and the median of three batch predictions on the same CPU. Timings exclude loading and the hyperparameter search. They describe a particular run on an AMD Ryzen 7 5700U.

## Results

### Evaluation protocol changed the model ranking

The random test contained 1,345 closed-eye samples. The chronological test contained 280, spread over five closed-eye stretches. The table gives percentages except for the final column, which gives seconds for one fit on the chronological training set.

| Model | Random BA | Chronological BA | Chronological accuracy | Chronological macro F1 | Fit (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Training majority | 50.00 | 50.00 | 9.35 | 8.55 | <0.001 |
| Logistic regression | 61.80 | 58.99 | 27.67 | 27.02 | 0.016 |
| Linear SVM | 61.59 | 58.38 | 26.57 | 26.05 | 0.017 |
| Polynomial SVM | 91.42 | 52.66 | 49.30 | 40.38 | 1.993 |
| RBF SVM | 92.20 | 55.13 | 48.56 | 40.53 | 1.526 |

Logistic regression led on chronological BA. It recovered 273 of 280 closed-eye rows, but correctly classified only 556 of 2,716 open-eye rows. The RBF model correctly classified 1,278 open and 177 closed. That trade-off explains why it had better accuracy and macro F1 despite lower BA. The RBF and polynomial hyperparameters selected for the primary random and chronological comparisons were identical. [Metrics, confusion counts and timings](../results/temporal.csv)

![Balanced accuracy for primary protocols and for gaps with equal-size controls](../results/temporal.png)

On the random test, 96.46% of observations had a training neighbor one sample away. Copying the label of the nearest training timestamp gave 99.87% BA. For the chronological test, the median distance was 1,498.5 samples. The nearest training timestamp was the last training row for every test case, giving 50% BA. These numbers establish the strength of the temporal cue. The EEG models used channel amplitudes alone.

With a 128-sample gap, RBF BA was 43.93% versus 54.13% for its same-size no-gap control. At 640 samples it was 45.40% versus 54.72%. The longer gap did not produce a further decline. Logistic regression was slightly better with the 128-sample gap than with its control (58.22% versus 57.84%). Distance, composition of the retained history and inner validation all change across these comparisons.

### Feature count and training size

On the development block the tuned kernels surpassed the linear estimators. BA was 53.07% for polynomial, 51.13% for RBF, 42.62% for logistic regression and 42.72% for the linear SVM. Fixed-setting ablations also showed substantial variation with channel identity. At eight channels RBF BA ranged from 40.4% to 56.7% across subsets, compared with 52.7% on all channels. AF3 and AF4 had a training rank correlation of 0.89, suggesting some shared information. [Channel subsets and scores](../results/features.csv)

![Four models evaluated on training-ranked and random nested channel subsets](../results/features.png)

| Training prefix | Rows | Logistic BA | Linear SVM BA | Polynomial BA | RBF BA |
| --- | ---: | ---: | ---: | ---: | ---: |
| 10% | 899 | 61.9% | 56.3% | 71.5% | 75.7% |
| 25% | 2,247 | 75.0% | 75.3% | 70.9% | 65.9% |
| 50% | 4,494 | 39.5% | 39.6% | 54.4% | 56.1% |
| 75% | 6,741 | 52.5% | 51.8% | 70.3% | 65.4% |
| 100% | 8,988 | 42.6% | 42.7% | 53.0% | 52.7% |

No model improved from the smallest prefix to the largest. From 75% to 100%, training gained 2,247 closed-eye rows and no new transition. RBF fit time rose from about 0.009 s at 10% to 0.75 s at 100%, while logistic regression rose from 0.009 s to 0.026 s. Prediction times also increased for the kernels. [Learning curves and measured costs](../results/samples.csv)

![Balanced accuracy and logarithmic fit and prediction time curves for five chronological prefixes](../results/samples.png)

## Discussion

The nonlinearity hypothesis was supported on the random test and development assessment. It failed on the primary chronological test by the prespecified BA metric. There the RBF cost about 94 times as much to fit as logistic regression and scored 3.86 percentage points lower. Its higher macro F1 could matter for a task with different error costs. This recording gives little reason to pay the kernel cost solely to improve forward BA.

The feature and sample hypotheses also received limited support. Channel identity mattered, and longer histories changed state balance and signal distribution. Adjacent rows add many measurements of a sustained state. Learning curves from these prefixes cannot estimate the benefit of collecting more independent sessions.

The protocol hypothesis received the clearest support. The random-to-chronological drop was 37.07 percentage points for RBF and 2.81 points for logistic regression. Temporal proximity plausibly contributes to this difference. The test periods, class-conditional signal distributions and label prevalence also differ, so the gap cannot be assigned entirely to proximity.

## Limitations

There is one participant, one headset session, one main random seed and one final chronological cutoff. Even 280 closed-eye test rows represent only five contiguous stretches, two of which touch a test boundary. Conventional row-wise confidence intervals would treat correlated observations as independent. The comparisons are descriptive. The primary protocols reuse the same recording and have different test rows. A single inner validation block can also be sensitive to drift.

The camera labels observable eye state. Electrical activity associated with eye movement, electrode artifacts and other time-varying signals can all predict it. A correct eye-state prediction therefore cannot establish a latent cognitive mechanism. The acquisition file supplies neither an independent artifact annotation nor repeated sessions to disentangle those explanations.

## Future work

For ENIGMA, define the behavioral outcome, prediction horizon and baseline available at prediction time before data collection. Record repeated sessions on different days, reserve complete sessions for testing, and count distinct behavioral episodes as well as rows. Evaluate personal generalization on later days, then use held-out participants if the question expands to generalization across people. A timestamp or persistence baseline can reveal how much apparent prediction is available from the sampling schedule alone.

## References

1. Oliver Roesler (2013). EEG Eye State, UCI Machine Learning Repository. [Dataset and attribution](https://doi.org/10.24432/C57G7J)
2. Scikit-learn documentation. [Linear models](https://scikit-learn.org/stable/modules/linear_model.html) · [Support vector machines](https://scikit-learn.org/stable/modules/svm.html)
3. Scikit-learn documentation. [Evaluation on time-dependent data](https://scikit-learn.org/stable/modules/cross_validation.html#time-series-split)
