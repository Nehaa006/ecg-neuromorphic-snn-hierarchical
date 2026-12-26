# Hierarchical ECG Classification with Spiking Neural Networks

A research project exploring ECG heartbeat classification using a two-stage recurrent Spiking Neural Network (SNN) trained on the MIT-BIH Arrhythmia Database.

## Project Overview

The project investigates whether recurrent leaky integrate-and-fire (LIF) neurons can classify ECG heartbeats using waveform morphology and rhythm information.

- **Stage 1** — Classifies beats as normal or abnormal.
- **Stage 2** — Classifies abnormal beats into S, V and F categories.

## ECG Classes

| Class | Description |
|---|---|
| N | Normal |
| S | Supraventricular ectopic |
| V | Ventricular ectopic |
| F | Fusion |

## Technologies Used

- Python
- PyTorch
- Spiking Neural Networks
- WFDB
- NumPy and SciPy
- Scikit-learn
- Matplotlib and Seaborn

## Methodology

1. Extract ECG waveforms and beat annotations from MIT-BIH.
2. Apply signal filtering and extract morphology and RR-interval features.
3. Encode waveform differences into events.
4. Split data into training, validation and test sets by patient.
5. Train the two-stage recurrent LIF network using surrogate gradients and focal loss.
6. Calibrate classification thresholds using validation data.
7. Evaluate performance using confusion matrices, precision, recall, F1, ROC and precision-recall curves.

## Results

The adjusted patient-disjoint DS2 test set contains 47,498 beats from 21 subjects.

| Metric | Result |
|---|---:|
| Accuracy | 93.56% |
| Macro F1 | 0.4360 |
| Macro recall | 0.4666 |
| Majority-class baseline | 88.71% |

### Class-wise Performance

| Class | Precision | Recall | F1 |
|---|---:|---:|---:|
| N | 0.9595 | 0.9880 | 0.9736 |
| S | 0.0000 | 0.0000 | 0.0000 |
| V | 0.6862 | 0.8783 | 0.7705 |
| F | 0.0000 | 0.0000 | 0.0000 |

The model performs best on normal and ventricular beats. Detection of S and F remains a major limitation.

## Visualizations

![Normalized Confusion Matrix](outputs/plots/confusion_matrix_normalized.png)

### Training Curves

![Training Curves](outputs/plots/training_curves.png)

### ROC Curves

![ROC Curves](outputs/plots/roc_auc_curves.png)

### Precision Recall Curves

![Precision Recall Curves](outputs/plots/precision_recall_curves.png)

### Split Performance

![Split Performance](outputs/plots/split_metrics_comparison.png)

## Project Structure

```text
ecg-neuromorphic-snn-hierarchical/
├── config.py
├── requirements.txt
├── data/
│   ├── raw/
│   └── processed/
├── src/
│   ├── models/
│   ├── training/
│   └── decision.py
├── scripts/
│   ├── preprocess_data.py
│   ├── split_dataset.py
│   ├── train_stage1.py
│   ├── train_stage2.py
│   ├── calibrate_class_margins.py
│   ├── evaluate_and_plot.py
│   └── evaluate_splits.py
├── outputs/
│   ├── checkpoints/
│   ├── plots/
│   └── tables/
└── web_app/
```

## Installation

```bash
python -m venv .venv
```

Activate the environment on Windows.

```powershell
.\.venv\Scripts\Activate.ps1
```

Install dependencies.

```bash
python -m pip install -r requirements.txt
```

## Dataset

Download the MIT-BIH Arrhythmia Database from [PhysioNet](https://physionet.org/content/mitdb/1.0.0/).

Place the required `.hea`, `.dat` and `.atr` files in `data/raw/`.

## Run the Pipeline

```bash
python scripts/preprocess_data.py
python scripts/split_dataset.py
python scripts/train_stage1.py
python scripts/train_stage2.py
python scripts/calibrate_class_margins.py
python scripts/evaluate_and_plot.py
python scripts/evaluate_splits.py
```

## Interactive ECG Viewer

```bash
python web_app/server.py
```

Open `http://127.0.0.1:8000` to view ECG waveforms, reference annotations and predictions.

## Limitations

- Significant class imbalance.
- Zero recall for S and F on the reported test split.
- Beat positions depend on reference annotations.
- Waveform extraction requires samples after the annotated peak.
- No clinical validation has been performed.

## Future Work

- Improve minority class classification.
- Compare with conventional neural network baselines.
- Evaluate independent R-peak detection.
- Validate on additional ECG datasets.

## References

- [MIT-BIH Arrhythmia Database](https://physionet.org/content/mitdb/1.0.0/)
- [PyTorch](https://pytorch.org/)
- [WFDB Python](https://wfdb.readthedocs.io/)

## Author

Nehaa Lakshmi

This project was developed for research and educational purposes.
