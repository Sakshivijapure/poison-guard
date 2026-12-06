# PoisonGuard: Detecting and Preventing Data Poisoning in ML Pipelines

An end-to-end pipeline that detects poisoned training data, removes it,
retrains the model, and gates incoming data batches. Built on Fashion-MNIST
with three simulated attacks.

## The problem

Data poisoning means an attacker inserts manipulated samples into training
data so the model learns wrong or hidden behavior. This project simulates
three attacks:

- **Label flipping:** labels changed to a wrong class (5% of data)
- **Backdoor:** a white 3x3 corner patch plus relabeling to class 0 (3%)
- **Outlier injection:** random black/white static with random labels (2%)

## Approach

1. **Label-error detector:** 5-fold cross-validation; score = 1 - P(given label)
2. **Outlier detector:** PCA + Isolation Forest
3. **Backdoor detector:** per-class activation clustering, with a check
   against a reference model trained on a small trusted clean set, to
   avoid false alarms from natural sub-groups
4. **Combined risk score:** rank-normalize each score, take the max
5. **Cleaning:** remove the top 10% riskiest samples, then retrain
6. **Batch gate:** reconstruction-error check for outliers and a
   label-disagreement check for incoming batches

## Results

| Model | Clean test accuracy | Attack success rate |
|---|---|---|
| Clean (baseline) | 0.867 | 0.013 |
| Poisoned | 0.8575 | 0.999 |
| Cleaned (ours) | 0.8614 | 0.083 |

Detection (combined score): overall AUC 0.973, precision@5912 0.753.

Share of each type removed at a 10% budget: backdoor 98.1%,
label flip 72.8%, outlier 56.3%; 2.8% of clean data was lost.

![results](results.png)

## Findings worth noting

- Clean accuracy barely changes under attack (0.867 to 0.8575), so accuracy
  alone would miss the backdoor. Attack success rate is the key metric.
- The label-error detector scored AUC 0.085 on backdoors: the model learns
  the trigger and agrees with the poisoned label, so the backdoor hides
  from it.
- Leaving only 88 stamped samples in the training data (0.14%) kept
  ASR at 0.81, so backdoor removal has to be near-complete.
- Just 34 surviving stamped images (about 0.06% of the data) were enough
  to keep ASR at 0.083 after cleaning.
- A gate using PCA + Isolation Forest missed injected static entirely;
  switching to reconstruction error caught it.

## Limitations

- One dataset, one simple trigger (white 3x3 corner), one seed.
  Small ASR differences (about 0.01) are within noise.
- `AGREE_MAX = 0.1` was chosen by looking at this data, so it is tuned
  to this attack.
- The backdoor check needs a small trusted clean set.
- The batch gate missed a 3% backdoor batch and cannot tell label flips
  from backdoors.
- Only 56% of outliers were removed at the 10% budget.
- ASR after cleaning is 0.083 vs 0.013 for the clean baseline. A diagnostic
  that removed the 34 surviving stamped samples (using the answer key)
  brought ASR to 0.013, while removing surviving flips or outliers did not.
  So the residual comes from backdoor samples the detector missed.
- The removal budget must be at least about the poison rate to work
  (the sweep showed ASR still 0.9957 at 3% and 0.0713 at 6%).

## Run it

The first run takes several minutes while detector scores are computed.

```bash
pip install -r requirements.txt
python run_pipeline.py
```