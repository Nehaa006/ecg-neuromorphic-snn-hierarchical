"""Extract causal morphology and RR features from the canonical AAMI records."""
import os
import sys

import numpy as np
import torch
import wfdb
from scipy.signal import butter, sosfilt

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
import config

AAMI = {"N": 0, "L": 0, "R": 0, "e": 0, "j": 0,
        "A": 1, "a": 1, "J": 1, "S": 1, "V": 2, "E": 2, "F": 3}


def _causal_rr_features(rr, beat_index):
    """Return RR features available strictly before beat_index."""
    if beat_index < 4:
        return None
    history5 = rr[max(0, beat_index - 5):beat_index]
    history10 = rr[max(0, beat_index - 10):beat_index]
    pre1, pre2 = rr[beat_index - 1], rr[beat_index - 2]
    pre3, pre4 = rr[beat_index - 3], rr[beat_index - 4]
    mean5 = max(float(np.mean(history5)), 1e-4)
    mean10 = max(float(np.mean(history10)), 1e-4)
    return np.asarray([
        pre1, pre2, pre3, pre4,
        pre1 / mean5, pre1 / mean10,
        pre1 - pre2, float(np.std(history5)),
    ], dtype=np.float32)


def features_for_record(record_id, return_samples=False):
    record = os.path.join(config.DATA_RAW_DIR, str(record_id))
    rec = wfdb.rdrecord(record)
    ann = wfdb.rdann(record, "atr")
    sig = np.asarray(rec.p_signal[:, 0], dtype=np.float64)
    fs = float(rec.fs)
    sos = butter(3, 0.5, btype="highpass", fs=fs, output="sos")
    sig = sosfilt(sos, sig)
    peaks = np.asarray(ann.sample, dtype=np.int64)
    rr = np.diff(peaks).astype(np.float64) / fs
    if len(rr) < 3:
        return ([], [], [], sig.astype(np.float32), fs) if return_samples else ([], [])

    offsets = np.linspace(-0.20, 0.30, 192) * fs
    out_x, out_y, out_samples = [], [], []
    for i, (peak, symbol) in enumerate(zip(peaks, ann.symbol)):
        if symbol not in AAMI:
            continue
        timing = _causal_rr_features(rr, i)
        if timing is None:
            continue
        pos = peak + offsets
        if pos[0] < 0 or pos[-1] >= len(sig):
            continue
        left = np.minimum(np.floor(pos).astype(np.int64), len(sig) - 2)
        frac = pos - left
        morph = sig[left] * (1.0 - frac) + sig[left + 1] * frac
        morph = (morph - np.median(morph[:77])).astype(np.float32)

        events = np.zeros((config.TIME_STEPS, config.INPUT_DIM), dtype=np.float32)
        chunks = np.array_split(morph, config.TIME_STEPS)
        previous = 0.0
        for t, chunk in enumerate(chunks):
            derivative = np.diff(np.r_[previous, chunk])
            start = sum(len(c) for c in chunks[:t])
            events[t, start:start + len(derivative)] = (
                np.sign(derivative) * (np.abs(derivative) >= config.DELTA_V)
            )
            events[t, 192:] = timing
            previous = float(chunk[-1])
        out_x.append(events)
        out_y.append(AAMI[symbol])
        out_samples.append(int(peak))
    if return_samples:
        return out_x, out_y, out_samples, sig.astype(np.float32), fs
    return out_x, out_y


def main():
    os.makedirs(config.DATA_DIR, exist_ok=True)
    required = [*config.DS1_RECORDS, *config.DS2_RECORDS]
    assert len(config.DS1_RECORDS) == 22 and len(config.DS2_RECORDS) == 22
    assert not set(config.DS1_RECORDS) & set(config.DS2_RECORDS)
    assert not set(required) & set(config.EXCLUDED_PACED_RECORDS)
    missing = [rid for rid in required
               if not all(os.path.exists(os.path.join(config.DATA_RAW_DIR, f"{rid}{ext}"))
                          for ext in (".hea", ".dat", ".atr"))]
    if missing:
        raise FileNotFoundError(f"Missing required WFDB files for records: {missing}")

    X, y, ids = [], [], []
    for rid in required:
        try:
            xb, yb = features_for_record(rid)
        except Exception as exc:
            raise RuntimeError(f"Failed to read MIT-BIH record {rid}: {exc}") from exc
        X.extend(xb)
        y.extend(yb)
        ids.extend([rid] * len(yb))
        print(f"{rid}: {len(yb):,} causal AAMI beats")
    if not X:
        raise RuntimeError("No beats extracted; check data/raw")
    torch.save(torch.tensor(np.asarray(X), dtype=torch.float32), os.path.join(config.DATA_DIR, "X_beats.pt"))
    torch.save(torch.tensor(y, dtype=torch.long), os.path.join(config.DATA_DIR, "y_labels.pt"))
    torch.save(torch.tensor(ids, dtype=torch.long), os.path.join(config.DATA_DIR, "record_ids.pt"))
    print(f"Saved {len(X):,} beats with 8 causal rhythm features; now run scripts/split_dataset.py")


if __name__ == "__main__":
    main()
