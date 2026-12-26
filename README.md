# Hierarchical ECG Classification with Recurrent Spiking Neural Networks

This research prototype evaluates a two-stage recurrent leaky integrate-and-fire network on annotated MIT-BIH ECG beats. Stage 1 separates N from abnormal beats. Stage 2 distinguishes S, V and F. The pipeline uses PyTorch, WFDB, SciPy and scikit-learn.

## Scope

The four labels are normal (N), supraventricular ectopic (S), ventricular ectopic (V) and fusion (F). Unmapped labels including Q and paced records 102, 104, 107 and 217 are excluded. This is a four-class subset. Beat positions come from database annotations. The waveform window extends 300 ms after the annotated peak, so the pipeline is not an end-to-end streaming detector. No clinical validation has been performed.

## Evaluation

Records 201 and 202 belong to the same subject and are grouped in validation. The adjusted split contains 18 training records, five validation records from four subjects, and 21 independent test records. Scaling is fit on training data only. Calibration selects offsets and a routing threshold on validation data using the final checkpoints. DS2 is excluded from selection.

The regenerated DS2 evaluation contains 47,498 beats. Accuracy is 93.56%, macro F1 is 0.4360 and macro recall is 0.4666. The always-N baseline is 88.71%.

| Class | Precision | Recall | F1 | Beats |
| --- | ---: | ---: | ---: | ---: |
| N | 0.9595 | 0.9880 | 0.9736 | 42,134 |
| S | 0.0000 | 0.0000 | 0.0000 | 1,780 |
| V | 0.6862 | 0.8783 | 0.7705 | 3,197 |
| F | 0.0000 | 0.0000 | 0.0000 | 387 |

The model fails to correctly identify S and F on this test split. Accuracy is dominated by N beats. These results do not establish reliable four-class detection. Metrics are pooled by beat, and beats from the same subject are correlated.

![Normalized confusion matrix](outputs/plots/confusion_matrix_normalized.png)

See [test metrics](outputs/tables/ds2_final_metrics.json), [split metrics](outputs/tables/split_performance_metrics.csv), [training curves](outputs/plots/training_curves.png), [ROC curves](outputs/plots/roc_auc_curves.png) and [precision recall curves](outputs/plots/precision_recall_curves.png). ROC and precision recall use joint model scores before thresholding. Activity estimates are theoretical and do not measure device energy.

## Reproduce

Install Python dependencies with `python -m pip install -r requirements.txt`. Obtain the [MIT-BIH Arrhythmia Database](https://physionet.org/content/mitdb/1.0.0/) under its terms and place the required WFDB files in `data/raw/`.

Run from the project root.

```powershell
python scripts/preprocess_data.py
python scripts/split_dataset.py
python scripts/train_stage1.py
python scripts/train_stage2.py
python scripts/calibrate_class_margins.py
python scripts/evaluate_and_plot.py
python scripts/evaluate_splits.py
```

The local viewer starts with `python web_app/server.py`. Open http://127.0.0.1:8000.

Generated data and checkpoints are local files ignored by Git. Hardware export is an optional prototype and is outside the evaluation reported here.
