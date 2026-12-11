# Learning notes

## 1. Explore one continuous recording

The acquisition script reads the named ARFF member of the UCI ZIP archive and checks its SHA-256 digest. The DataFrame index preserves acquisition order. We use row indices because the file supplies no individual timestamps.

There are 8,257 open and 6,723 closed observations, with no missing values. In the first 8,988 rows, the label changes just 13 times. Consecutive labels agree about 99.86% of the time. For independent labels with closed-eye prevalence p the expected agreement would be p² + (1−p)², about 52.5%. A random split can place almost identical moments on both sides.

The channel table reports extrema and lag-one Pearson and rank correlations. For AF3 the correlations are 0.56 and 0.97, respectively. A few large excursions can dominate amplitude-based correlation. The plot trims only the visible vertical range. All observations remain in the data.

Before proceeding, explain why 14,980 rows from one short recording provide much less information about new participants than 14,980 independent recordings would.

## Experiment plan recorded before model fitting

Use the first 60% for development training, the next 20% for development assessment and the final 20% for the chronological test. The last quarter of the development training block contains only closed eyes. Use the first half of each temporal training block for inner fitting and the second half for inner validation, and report class support. Keep the assessment and test separate. Select kernel settings by balanced accuracy. Fit amplitude clipping bounds (0.5th and 99.5th percentiles) and standardization on each fit partition to limit the influence of extreme readings.

Hypotheses: nonlinear boundaries improve balanced accuracy, extra channels and observations help with diminishing returns, and random splitting gives higher scores because nearby observations share state and signal. Compare predeclared gaps of 0, 128 and 640 samples before the same final block. A gap changes the available training history, so include a same-size recent-history control. These are exploratory within-recording comparisons.

## 2. Compare the majority rule and two linear objectives

All three models train on rows 0–8,987 and predict rows 8,988–11,983. The majority flips between blocks. Predicting closed everywhere gives 31.5% accuracy and 50% balanced accuracy. Logistic regression and the linear SVM reach only 42.6% and 42.7% balanced accuracy. Inspect the confusion matrices to see how few open-eye rows either recovers.

In standardized coordinates both classifiers use the score w·x + b. Logistic regression minimizes regularized log loss and the sigmoid converts its score into an estimated probability. The SVM minimizes regularized squared hinge loss, applying a penalty when the signed margin is below one. The notebook gives both equations. C controls the trade-off between data fit and regularization. Here C is fixed at 1 for both estimators.

Training time includes fitting the clipping bounds, scaler and classifier. Prediction time is the median of three calls on the entire evaluation block, including transformation. A single fit time varies with hardware and load. Before proceeding, derive balanced accuracy from a confusion matrix and explain why a probability estimate and a margin score convey different information.

## 3. Compare polynomial and RBF decision boundaries

The polynomial kernel learns interactions among channels. The RBF uses distances, with gamma controlling the range of influence. Each model combines similarities to support vectors. See notebook 03 for the equations and the complete 12-candidate validation table.

Inner validation selected polynomial degree 3, C=1, gamma=1/14 and RBF C=4, gamma=1/14. On the separate development assessment their balanced accuracies were 53.1% and 51.1%. Nonlinearity helped relative to the linear models on this block, but both kernels still mislabeled most open-eye samples. Predicting the block took about 0.16–0.17 seconds per kernel.

Before proceeding, explain how an implicit feature map allows a classifier to express interactions without allocating explicit columns for each one, and why maximizing a validation score can overestimate performance on new blocks.

## 4. Vary channel count

Within the training block, rank each channel by the absolute correlation between its amplitude ranks and the binary label. This is equivalent to absolute Spearman correlation for a binary target. Take prefixes of 2, 4 and 8 channels and compare them with three fixed random permutations. For 14 channels all orderings give the same set. Each model sees the same rows and channels for a given comparison.

To isolate the subset comparison we use fixed settings, with C=1, polynomial degree 2 and gamma=1/k for k standardized channels. Gamma scales with dimension because typical squared distances grow with channel count. These diagnostic fits answer a different question from separately tuning every subset. A marginal ranking can overlook a channel whose main value comes from an interaction.

AF3 and AF4 have a training-block Spearman correlation of 0.89. This suggests overlapping amplitude information. It cannot establish that either channel is dispensable in another session or in a nonlinear combination. Before proceeding, explain why a feature ranking that uses evaluation labels would leak information into the comparison.

At eight channels the RBF ranged from 40.4% to 56.7% balanced accuracy across subsets. All 14 gave 52.7%. The ranked logistic model fell from 29.8% with four channels to 20.7% with eight. Neither more channels nor a stronger training association guaranteed better later performance.

## 5. Vary training history

At each fraction take the earliest rows of the 8,988-row training block, keeping all 14 channels. Refit clipping bounds, scaling and fixed-setting estimators from scratch on each prefix. Each curve uses the same 2,996 later evaluation samples. The smallest prefix contains 216 open and 683 closed readings. It includes just two label transitions.

A tenfold increase in rows also changes the mix of states, signal drift, the latest observed time and the number of transitions. This curve measures how well accumulated history predicts a later block. It cannot isolate the effect of adding independent observations. Before proceeding, explain why adding more rows can move the training distribution farther away from the assessment distribution.

RBF led at 10% (75.7% balanced accuracy) and the linear SVM led at 25% (75.3%). Every model scored lower at 100% than at 10%. The linear SVM lost the least between those endpoints, about 13.6 percentage points. RBF fit time rose from about 0.009 s to 0.75 s, while logistic fit time rose from about 0.009 s to 0.026 s. Intermediate values show why the endpoints alone give an incomplete picture.

## 6. Measure temporal generalization

The primary protocols use equal numbers of training and test rows. The random split is stratified (seed 42). The chronological split predicts the last fifth from the first four fifths. Kernel tuning uses a separate half-and-half split inside each training partition, stratified for random sampling and forward in time for blocked sampling. Each gap is also enforced at its inner validation boundary. All preprocessing is refit on the inner training rows and later on the outer training rows.

For the gap experiments, discard the most recent 128 or 640 training rows. The corresponding no-gap controls discard the earliest 128 or 640 rows. Each pair thus has equal training size and identical test observations. The histories still contain different signal segments, and tuning can select different settings. The design measures sensitivity to the available history.

To measure temporal proximity directly, assign each test row the label of the closest training timestamp. Break ties in favor of the earlier timestamp. This diagnostic uses no EEG values. On a forward test it predicts the final training label for the whole block. Before proceeding, explain why a successful timestamp-only rule would make a random-split EEG score difficult to interpret as evidence of generalization to a future recording.

Of the random test rows, 96.46% are immediately adjacent to a training row. Copying the nearest training label gives 99.87% balanced accuracy. The chronological test contains 2,716 open and 280 closed observations. Its median distance to training is 1,498.5 rows, and the timestamp-only rule gives 50%.

RBF balanced accuracy falls from 92.20% on the random test to 55.13% on the chronological test. Logistic regression changes from 61.80% to 58.99%. At a 640-row gap the polynomial SVM scores 43.57%, versus 51.65% for its equal-size no-gap control. At 128 rows logistic regression scores slightly higher with a gap. These comparisons support protocol sensitivity. The random and chronological tests contain different rows, and the few eye closures limit inference about other periods.

## 7. Interpret a model comparison

The final report uses balanced accuracy as the primary metric established in development. On the chronological test, logistic regression recovers 97.5% of closed-eye rows but only about 20.5% of open-eye rows. Their average is 59.0%. The RBF model recovers about 63.2% and 47.1%, respectively, and has the higher macro F1. Reporting the class counts makes this apparent disagreement between metrics intelligible.

Before interpreting a future ENIGMA result, identify the unit of generalization, the time at which predictors become available, the cost of each error and the number of independent behavioral episodes. Explain which hypothesis a held-out score can test and what additional measurements a causal claim would require.

The reproduction check used a fresh copy of the experiment source and the pinned environment. A rerun regenerated all eight modeling, tuning and split-audit CSVs and matched their non-timing columns. The three protocol regression checks passed. The online acquisition command was also exercised in an empty data directory.
