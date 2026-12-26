"""Select cascade thresholds on validation predictions from the final checkpoints."""
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
import config
from scripts.evaluate_and_plot import load_model, DEVICE


def main():
    x = torch.load(os.path.join(config.DATA_DIR, "X_val.pt"), weights_only=True)
    y = torch.load(os.path.join(config.DATA_DIR, "y_val.pt"), weights_only=True).numpy()
    records = torch.load(os.path.join(config.DATA_DIR, "record_ids_val.pt"), weights_only=True)
    if set(records.tolist()) != set(config.VAL_RECORDS):
        raise ValueError("Validation data does not match configured records")
    s1 = load_model(os.path.join(config.CHECKPOINT_DIR, "stage1_binary_snn.pth"), 2)
    s2 = load_model(os.path.join(config.CHECKPOINT_DIR, "stage2_arrhythmia_snn.pth"), 3)
    p1, p2 = [], []
    with torch.no_grad():
        for batch in x.split(256):
            a, _ = s1(batch.to(DEVICE))
            b, _ = s2(batch.to(DEVICE))
            p1.append(F.softmax(a, 1).cpu().numpy())
            p2.append(F.softmax(b, 1).cpu().numpy())
    p1, p2 = np.concatenate(p1), np.concatenate(p2)
    best = None
    # A small fixed grid limits selection on the scarce validation examples.
    import itertools
    offsets = (-0.2, 0.0, 0.2, 0.4)
    for s, v, f in itertools.product(offsets, repeat=3):
        adjusted = p2 + np.array([s, v, f], dtype=np.float32)
        cls = adjusted.argmax(1) + 1
        confidence = adjusted.max(1)
        for gate in (0.35, 0.5, 0.65, 0.8):
            pred = np.where((p1[:, 1] >= gate) & (confidence >= 1.0), cls, 0)
            cm = np.bincount(4 * y + pred, minlength=16).reshape(4, 4)
            tp = np.diag(cm)
            denom = cm.sum(0) + cm.sum(1)
            f1 = np.divide(2 * tp, denom, out=np.zeros(4), where=denom > 0)
            recalls = np.divide(tp, cm.sum(1), out=np.zeros(4), where=cm.sum(1) > 0)
            # Prefer normal recall >= 0.90 when feasible, then macro F1.
            key = (bool(recalls[0] >= 0.90), float(f1.mean()), -abs(s)-abs(v)-abs(f))
            if best is None or key > best[0]:
                best = (key, gate, s, v, f, f1, recalls)
    _, gate, s, v, f, f1, recalls = best
    result = {
        "stage1_threshold": gate, "stage2_conf_threshold": 1.0,
        "stage2_class_margins": {"S": s, "V": v, "F": f},
        "selection": "Fixed grid on DS1 validation using the final trained checkpoints",
        "validation_records": sorted(config.VAL_RECORDS),
        "used_ds2_for_selection": False,
        "validation_macro_f1": float(f1.mean()),
        "validation_class_f1": dict(zip(("N", "S", "V", "F"), map(float, f1))),
        "validation_recall": dict(zip(("N", "S", "V", "F"), map(float, recalls))),
    }
    os.makedirs("outputs/tables", exist_ok=True)
    with open("outputs/tables/thresholds_validation.json", "w", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
