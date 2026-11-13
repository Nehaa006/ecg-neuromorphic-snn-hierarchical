"""Extract 192-point R-centered morphology and four RR features from MIT-BIH."""
import os, sys
import numpy as np
import torch
import wfdb
from scipy.signal import butter, sosfiltfilt

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
import config

# Published AAMI inter-patient record split, adjusted to keep same-subject
# records 201/202 together in DS1 (PhysioNet warns they share a subject).
DS1 = (101,106,108,109,112,114,115,116,118,119,122,124,201,203,205,207,208,209,215,220,223,230,202)
DS2 = (100,103,105,111,113,117,121,123,200,210,212,213,214,219,221,222,228,231,232,233,234)
AAMI = {"N":0,"L":0,"R":0,"e":0,"j":0,"A":1,"a":1,"J":1,"S":1,"V":2,"E":2,"F":3}

def features_for_record(record_id, return_samples=False):
    record = os.path.join(config.DATA_RAW_DIR, str(record_id))
    rec = wfdb.rdrecord(record)
    ann = wfdb.rdann(record, "atr")
    sig = np.asarray(rec.p_signal[:, 0], dtype=np.float64)
    fs = float(rec.fs)
    # Per-record baseline removal followed by per-record z-score normalization.
    sos = butter(3, 0.5, btype="highpass", fs=fs, output="sos")
    sig = sosfiltfilt(sos, sig)
    sig = (sig - sig.mean()) / max(sig.std(), 1e-8)
    peaks = np.asarray(ann.sample, dtype=np.int64)
    rr = np.diff(peaks).astype(np.float64) / fs
    if not len(rr): return [], []
    med = max(float(np.median(rr)), 1e-4)
    pre = np.r_[rr[0], rr]
    post = np.r_[rr, rr[-1]]
    # Local average excludes future intervals; endpoints use available history.
    local = np.array([np.mean(pre[max(0,i-9):i+1]) for i in range(len(peaks))])
    ratio = pre / np.maximum(local, 1e-5)
    # Window is [-200ms,+300ms], sampled to exactly 192 points.
    offsets = np.linspace(-0.20, 0.30, 192) * fs
    out_x, out_y, out_samples = [], [], []
    for i, (peak, symbol) in enumerate(zip(peaks, ann.symbol)):
        if symbol not in AAMI: continue
        pos = peak + offsets
        if pos[0] < 0 or pos[-1] >= len(sig): continue
        left = np.minimum(np.floor(pos).astype(np.int64), len(sig) - 2)
        frac = pos - left
        morph = (sig[left] * (1.0 - frac) + sig[left + 1] * frac).astype(np.float32)
        timing = np.asarray([pre[i]/med, post[i]/med, local[i]/med, ratio[i]], dtype=np.float32)
        feat = np.r_[morph, timing]
        # Dynamic derivative ON/OFF encoding over ten ordered chunks. Signed
        # events keep the mandated 196 channels while retaining polarity.
        events = np.zeros((config.TIME_STEPS, config.INPUT_DIM), dtype=np.float32)
        chunks = np.array_split(morph, config.TIME_STEPS)
        previous = 0.0
        for t, chunk in enumerate(chunks):
            derivative = np.diff(np.r_[previous, chunk])
            # Place each derivative event at the corresponding morphology index.
            start = sum(len(c) for c in chunks[:t])
            events[t, start:start+len(derivative)] = np.sign(derivative) * (np.abs(derivative) >= config.DELTA_V)
            previous = float(chunk[-1])
            events[t, 192:] = timing
        # Include the standardized continuous feature in the sequence mean
        # representation; training scaler remains fit on DS1 train only.
        out_x.append(events)
        out_y.append(AAMI[symbol])
        out_samples.append(int(peak))
    if return_samples:
        return out_x, out_y, out_samples, sig.astype(np.float32), fs
    return out_x, out_y

def main():
    os.makedirs(config.DATA_DIR, exist_ok=True)
    X, y, ids = [], [], []
    missing = []
    for rid in (*DS1, *DS2):
        if not os.path.exists(os.path.join(config.DATA_RAW_DIR, f"{rid}.hea")):
            missing.append(rid)
            print(f"Skipping unavailable record {rid}: no .hea file")
            continue
        try:
            xb, yb = features_for_record(rid)
        except Exception as exc:
            raise RuntimeError(f"Failed to read MIT-BIH record {rid} at {config.DATA_RAW_DIR}: {exc}") from exc
        X.extend(xb); y.extend(yb); ids.extend([rid]*len(yb))
        print(f"{rid}: {len(yb):,} AAMI beats")
    if not X: raise RuntimeError("No beats extracted; check data/raw")
    torch.save(torch.tensor(np.asarray(X), dtype=torch.float32), os.path.join(config.DATA_DIR,"X_beats.pt"))
    torch.save(torch.tensor(y, dtype=torch.long), os.path.join(config.DATA_DIR,"y_labels.pt"))
    torch.save(torch.tensor(ids, dtype=torch.long), os.path.join(config.DATA_DIR,"record_ids.pt"))
    if missing:
        print(f"WARNING: unavailable requested records: {missing}")
    print(f"Saved {len(X):,} beats ({config.INPUT_DIM} features, T={config.TIME_STEPS}); now run scripts/split_dataset.py")

if __name__ == "__main__": main()
