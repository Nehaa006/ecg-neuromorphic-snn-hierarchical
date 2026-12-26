# 🫀 Hierarchical ECG Classification Using Spiking Neural Networks

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-orange?logo=pytorch)
![SNN](https://img.shields.io/badge/Architecture-Spiking%20Neural%20Network-purple)
![Dataset](https://img.shields.io/badge/Dataset-MIT--BIH-green)
![ESP32](https://img.shields.io/badge/Deployment-ESP32--S3-red)

## 📌 Project Overview

This project explores ECG heartbeat classification using a hierarchical Spiking Neural Network (SNN) architecture.

The system combines ECG waveform morphology, rhythm features, and recurrent Leaky Integrate-and-Fire (LIF) neurons to classify heartbeats into four AAMI categories.

The project includes a complete machine learning pipeline covering preprocessing, model training, evaluation, visualization, and an embedded deployment prototype.

**Research use only. This model has not been clinically validated and must not be used for medical diagnosis.**

## 🎯 Objectives

- Classify ECG beats using recurrent spiking neural networks.
- Explore hierarchical classification for normal and abnormal heartbeats.
- Evaluate performance on held-out ECG records.
- Investigate class imbalance and minority-class detection.
- Explore weight quantization for embedded inference.
- Visualize ECG signals and model predictions through a local web application.

## 🧠 Model Architecture

The system uses a two-stage hierarchical classifier.

### Stage 1 — Binary Classification

The first SNN determines whether a heartbeat is:

- Normal (N)
- Arrhythmic (non-N)

### Stage 2 — Arrhythmia Classification

Beats routed as arrhythmic are passed to a second SNN that predicts:

- S — Supraventricular ectopic beat
- V — Ventricular ectopic beat
- F — Fusion beat

### Classification Pipeline

```text
ECG Signal
    |
    v
Signal Preprocessing
    |
    v
Morphology + RR Feature Extraction
    |
    v
Stage 1: Recurrent LIF SNN
    |
    +------ Normal --> N
    |
    +------ Arrhythmic
                |
                v
         Stage 2: Recurrent LIF SNN
                |
                +---- S
                +---- V
                +---- F
```

### Network Configuration

| Parameter | Stage 1 | Stage 2 |
|---|---|---|
| Input features | 200 | 200 |
| Time steps | 10 | 10 |
| Projection neurons | 32 | 48 |
| Recurrent neurons | 32 | 48 |
| Hidden neurons | 16 | 24 |
| Output classes | 2 | 3 |
| LIF beta | 0.25 | 0.25 |
| Spike threshold | 1.0 | 1.0 |

The implementation uses surrogate gradients to train the spiking neurons through backpropagation.

## 📊 Dataset

The project uses the MIT-BIH Arrhythmia Database from PhysioNet.

Dataset link

[MIT-BIH Arrhythmia Database](https://physionet.org/content/mitdb/1.0.0/)

### Beat Categories

| Class | Description |
|---|---|
| N | Normal |
| S | Supraventricular ectopic |
| V | Ventricular ectopic |
| F | Fusion |

### Dataset Splitting

The configured benchmark uses record-disjoint partitions.

- Training — 18 records
- Validation — 4 records
- Testing — 22 records

Four paced records are excluded from the configured benchmark.

The exact record lists are maintained in `config.py`.

## ⚙️ Preprocessing and Feature Engineering

The preprocessing pipeline performs the following operations.

1. Reads ECG signals and annotations using WFDB.
2. Applies a high-pass filter to reduce low-frequency drift.
3. Extracts waveform windows around annotated beat locations.
4. Converts waveform differences into thresholded event representations.
5. Extracts eight features from preceding RR intervals.
6. Scales features using statistics fitted on training records.

Each beat is represented using 192 morphology features and eight rhythm features across 10 time steps.

The current pipeline uses annotated beat locations and includes 0.30 seconds of post-peak signal. Independent beat detection and streaming inference require further development.

## 🔬 Training Methodology

The project includes several techniques for handling imbalanced ECG classes.

- Weighted focal loss
- Class-weighted sampling
- Stage 2 mixup
- Surrogate gradient learning
- Early stopping
- Learning-rate scheduling
- Record-grouped out-of-fold calibration
- Spike activity monitoring

Training settings, including learning rates, batch size, network dimensions, and random seed, are defined in `config.py`.

## 📈 Results

The following results come from the saved evaluation artifact:

[DS2 Final Metrics](outputs/tables/ds2_final_metrics.json)

### Overall Performance

| Metric | Result |
|---|---:|
| Accuracy | 92.90% |
| Majority-class baseline | 89.04% |
| Macro F1-score | 41.83% |
| Macro Recall | 41.05% |

The majority-class baseline always predicts the normal class and is calculated from the class counts in the same evaluation artifact.

### Class-wise Performance

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| N | 93.73% | 99.64% | 96.59% | 44,192 |
| S | 0.00% | 0.00% | 0.00% | 1,835 |
| V | 78.25% | 64.55% | 70.74% | 3,216 |
| F | 0.00% | 0.00% | 0.00% | 388 |

### Key Findings

- The saved model achieved 92.90% overall accuracy.
- Ventricular ectopic beats achieved a recall of 64.55%.
- The model struggled with supraventricular and fusion beats.
- Class imbalance substantially influenced overall accuracy.
- Macro F1 and per-class recall provide important additional information about performance.

These figures describe the saved artifact. Other saved tables may represent different runs.

## 📊 Visualizations

### Confusion Matrix

![Confusion Matrix](outputs/plots/confusion_matrix_normalized.png)

### Training Curves

![Training Curves](outputs/plots/training_curves.png)

### Precision-Recall Curves

![Precision Recall Curves](outputs/plots/precision_recall_curves.png)

### ROC-AUC Curves

![ROC Curves](outputs/plots/roc_auc_curves.png)

### Spike Activity

![Raster Plot](outputs/plots/raster_plot.png)

Additional visualizations are available in `outputs/plots/`.

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| PyTorch | Model training and inference |
| NumPy | Numerical processing |
| SciPy | Signal filtering |
| WFDB | ECG data loading |
| Scikit-learn | Scaling, splitting and evaluation |
| Matplotlib | Visualization |
| Seaborn | Statistical plots |
| C++ | Embedded inference implementation |
| ESP-IDF | ESP32-S3 firmware build |

## 📂 Project Structure

```text
ecg-neuromorphic-snn-hierarchical/
│
├── config.py
├── requirements.txt
├── pyproject.toml
├── README.md
│
├── data/
│   ├── raw/
│   └── processed/
│
├── src/
│   ├── models/
│   │   └── rmlp_snn.py
│   └── training/
│       └── loss.py
│
├── scripts/
│   ├── preprocess_data.py
│   ├── split_dataset.py
│   ├── train_stage1.py
│   ├── train_stage2.py
│   ├── train_common.py
│   ├── calibrate_class_margins.py
│   ├── evaluate_and_plot.py
│   ├── evaluate_splits.py
│   ├── export_esp32s3.py
│   └── experiments/
│
├── outputs/
│   ├── checkpoints/
│   ├── plots/
│   └── tables/
│
├── web_app/
│   ├── index.html
│   └── server.py
│
└── deployment/
    └── esp32s3/
```

## 🚀 Installation and Setup

### 1. Clone the Repository

Clone this repository using its GitHub URL and navigate to the project directory.

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate the environment on Windows.

```powershell
.\.venv\Scripts\Activate.ps1
```

For macOS or Linux.

```bash
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 4. Prepare the Dataset

Download the required MIT-BIH records from PhysioNet according to its terms.

Place the corresponding `.hea`, `.dat`, and `.atr` files inside:

```text
data/raw/
```

Refer to `DS1_RECORDS` and `DS2_RECORDS` in `config.py` for the required records.

### 5. Preprocess the Data

```bash
python scripts/preprocess_data.py
python scripts/split_dataset.py
```

### 6. Train the Models

```bash
python scripts/train_stage1.py
python scripts/train_stage2.py
```

### 7. Calibrate and Evaluate

```bash
python scripts/calibrate_class_margins.py
python scripts/evaluate_and_plot.py
```

Generated models, metrics, and plots are stored in the `outputs/` directory.

**Reproduction note:** Calibration can reuse cached out-of-fold predictions. Regenerate the cache after changes to data or training settings. The current calibration and inference implementations apply class margins differently, so their decision rules need to be reconciled before treating a new run as fully reproducible.

## 🌐 Interactive ECG Viewer

The project includes a local web application for examining ECG waveforms and predicted beat categories.

Start the viewer using:

```bash
python web_app/server.py
```

Open the following address in your browser.

```text
http://127.0.0.1:8000
```

The viewer requires the local ECG records, trained checkpoints, scaler, and calibration thresholds.

It supports inspection of:

- ECG waveforms
- Beat-level predictions
- Reference annotations
- Model output probabilities

## 🔧 ESP32-S3 Deployment Prototype

The project includes an export pipeline for exploring embedded SNN inference.

```bash
python scripts/export_esp32s3.py
```

The export generates:

- INT8 quantized weights
- C++ model weight headers
- Model metadata
- Quantization-related artifacts

The ESP32-S3 project is located in:

```text
deployment/esp32s3/
```

With ESP-IDF installed and initialized, run the following commands from that directory.

```bash
idf.py set-target esp32s3
idf.py build
```

The exported representation uses INT8 weights with floating-point activations, biases, and LIF state. Physical hardware latency and power consumption require further measurement.

## ⚠️ Limitations

- Low recall for S and F classes.
- Significant class imbalance in the dataset.
- Dependence on annotated beat locations.
- Calibration and inference margin calculations require alignment.
- Saved evaluation artifacts may correspond to different runs.
- Embedded hardware performance requires additional validation.
- No clinical validation has been performed.

## 🔮 Future Improvements

- Improve minority-class recall through better feature representations.
- Evaluate alternative imbalance-handling methods.
- Compare against conventional neural network baselines.
- Add independent R-peak detection.
- Reconcile calibration and inference decision rules.
- Validate quantized predictions against the PyTorch models.
- Benchmark latency, memory, and power on ESP32-S3 hardware.
- Evaluate on additional ECG datasets.

## 📚 References

- [MIT-BIH Arrhythmia Database — PhysioNet](https://physionet.org/content/mitdb/1.0.0/)
- [PyTorch Documentation](https://pytorch.org/docs/)
- [WFDB Python Documentation](https://wfdb.readthedocs.io/)
- [ESP-IDF Documentation](https://docs.espressif.com/projects/esp-idf/en/latest/esp32s3/)

## 👩‍💻 Author

Developed as a research-oriented project in Artificial Intelligence, Spiking Neural Networks, ECG signal processing, and embedded machine learning.

---

⭐ If you find this project interesting, consider giving the repository a star.
