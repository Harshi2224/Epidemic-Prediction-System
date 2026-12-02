# Model D — Validated Checkpoint Inference Metrics

**Evaluation set:** chronological snapshots 260–343, 14,112 region-weeks, 168 regions, 806 positive labels.

**Runtime:** Python 3.11.9; PyTorch 2.5.1+cpu; NumPy 1.26.4; Pandas 2.2.3; scikit-learn 1.5.2.

## Verification status

- All five frozen HGT-GRU checkpoints loaded successfully.
- Two inference runs each generated 57,792 scores across 344 snapshots and 168 regions.
- The two runs were exactly reproducible: maximum absolute score difference was `0.0`.
- The existing unit-test suite passed: 6 tests, 0 failures.
- The existing terminal demo ran, but it displays existing CSV data and does not execute model inference.

## Generated checkpoint inference vs stored master predictions

The comparison uses the 14,112 test rows. Stored `region_name` contains the opaque graph region ID; stored `region_id` is only the 0–167 positional index.

| Measurement | Result |
| --- | ---: |
| Score correlation | 0.9900 |
| Mean absolute error | 0.00800 |
| Maximum absolute difference | 0.08931 |
| Exact floating-point matches | 0 |

## Strict point-wise model metrics

Scores use the generated five-checkpoint ensemble and the stored country-specific decision thresholds.

| Metric | Result |
| --- | ---: |
| Precision | 0.2669 |
| Recall | 0.4715 |
| F1 | 0.3408 |
| ROC-AUC | 0.8482 |
| PR-AUC | 0.2777 |
| TN | 12,262 |
| FP | 1,044 |
| FN | 426 |
| TP | 380 |

## Lag-one-outbreak baseline

The baseline uses feature 16 (`vet_outbreak_lag1w`) from the frozen graph tensors and the same chronological graph labels.

| Metric | Result |
| --- | ---: |
| Precision | 0.2964 |
| Recall | 0.2990 |
| F1 | 0.2977 |
| ROC-AUC | 0.6280 |
| PR-AUC | 0.1287 |

## Interpretation and limitations

The regenerated checkpoint scores closely track the stored master predictions but are not identical, which points to an undocumented difference in the original stored-prediction procedure or artifact version. The strict point-wise results show strong ranking discrimination relative to the lag-one baseline, while alert precision remains limited by the 5.71% positive rate.

The executed Control A model consumes only ADM1-to-country and country-to-ADM1 edges. The packaged regional neighbor map and spatial adjacency information are not consumed in this inference code path.

## Output files

- `outputs/model_d/generated_checkpoint_inference.csv`
- `outputs/model_d/generated_checkpoint_inference_repeat.csv`
