# Window leakage in human activity recognition

How much easier is it to recognize an activity when the model has already seen
the person wearing the phone? And how much of that advantage comes from
training windows that share sensor readings with the evaluation windows?

On the UCI HAR training split, a 1-nearest-neighbor classifier lost **1.18
percentage points** when we replaced windows that shared half their readings.
It lost a further **11.11 points** when we replaced the remaining examples
from the target person with examples from someone else. The larger gap
matters when choosing how to validate a model for first-time users.

![Accuracy for each of 21 participants under three training protocols, with paired differences](results/comparison.png)

## What changed between evaluations?

The experiment uses the same 36 evaluation windows for each row of the table
within a comparison. Each training set contains every window from 19 common
participants plus 96 examples chosen as follows.

| Protocol | Source of the 96 examples | Accuracy |
| --- | --- | ---: |
| Allowed | The target person, with shared half-windows permitted | 92.94% |
| Purged | The target person, with every exact half-window match replaced | 91.76% |
| Unseen | Another participant, with no examples from the target person | 80.65% |

In the allowed condition, **6,962 of 15,120** predictions had at least one
training window with a matching half. The classifier actually chose such a
neighbor **2,499** times. Replacing those training rows changed a correct
prediction to an error 273 times and fixed 95 errors. The net difference is
178 / 15,120. All 21 target participants scored higher under purged than
unseen, with gaps ranging from 1.53 to 25.42 points.

**Separate UCI holdout.** Fitting the scaler and classifier on all 7,352
official training windows gave **2,460 / 2,947 correct (83.47%)** across nine
previously unseen participants. Giving each of the nine equal weight yielded
**83.11%**. This split uses a different population, training size and activity
mix, so the holdout score stands apart from the matched comparisons.

[Full results](results/metrics.json) include participant averages, paired
wins and losses, and holdout recall in UCI label order (walking, walking
upstairs, walking downstairs, sitting, standing, lying down).

## Reproduce the study

Use Python 3.11–3.13 and a POSIX shell from the repository root. The unit
tests use small constructed arrays and run offline after installation.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install --no-deps .
python -m pip check
python -m pytest -q
```

Download the official outer ZIP (about 61 MB) and leave it compressed.
The loader checks its SHA-256 digest before opening the nested data archive.

```sh
curl --fail --location --retry 3 --output .har.zip \
  'https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip'
OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  har-leakage --archive .har.zip --output reproduced
cmp results/metrics.json reproduced/metrics.json
```

The command writes both `metrics.json` and `comparison.png`. A successful
`cmp` prints nothing. GitHub Actions runs the tests and reproduces the
metrics on Python 3.11 and 3.13.

## Design

1. **Find shared readings.** Each window covers 2.56 seconds at 50 Hz.
   Split it into two blocks of 64 samples across six axes (total acceleration
   and body angular velocity). Within each person, index both blocks by their
   exact values after parsing and normalizing signed zeros. Link every pair of
   distinct windows sharing a block, regardless of label or file order.
   This finds **6,752 pairs** in the official training data.
2. **Match training sets.** Take each of the 21 training participants as
   the target and each of the other 20 as the donor in turn. For each ordered
   pair, shuffle windows within each activity using NumPy's
   `default_rng([20261226, target, donor])`. Reserve six target windows per
   activity for evaluation. Take 16 more per activity for the allowed set.
   For the purged set, skip every match to any evaluation window and take
   replacements from the same shuffled list. For the unseen set, draw 16
   windows per activity from the donor. This keeps training size and label
   counts fixed within each comparison. Evaluation rows never enter training.
3. **Keep the model fixed.** Compute the mean, population standard deviation
   and mean absolute first difference on each axis, giving 18 features per
   window. Fit the feature scaler once on the 19 common participants and use
   it for all three protocols. Predict the label of the closest training
   window in standardized Euclidean distance. Participant IDs enter only
   the split and overlap checks, never the feature vector.
4. **Pair the predictions.** Compare correctness on the same windows and
   average 720 predictions per target across 20 donors. Each target has equal
   weight. The nine official test participants stay outside this experiment.

## Limits

The 420 comparisons reuse people and windows. The 15,120 predictions per
protocol are dependent, so the reported differences are descriptive.
Exact matching can miss shifted or altered readings. It also cannot rule
out similar movements in the same recording session. Replacing a person's
examples changes both the wearer and recording context, which limits causal
interpretation. These results cover one device setup and one classifier.
For a new-user application, hold out entire people. For personalization,
a separate later session would help measure how long the benefit lasts.

## Data and license

Reyes-Ortiz, J., Anguita, D., Ghio, A., Oneto, L., & Parra, X. (2013).
[Human Activity Recognition Using Smartphones](https://doi.org/10.24432/C54S4K).
UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The code derives features and aggregate results from the released signals.
The repository excludes the source archive. Code is available under the
[MIT License](LICENSE).
