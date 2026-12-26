"""Create the strict record-disjoint AAMI train/validation/test datasets."""
import csv
import json
import os
import sys

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
import config

DS1 = tuple(config.DS1_RECORDS)
DS2 = tuple(config.DS2_RECORDS)
VAL_RECORDS = tuple(config.VAL_RECORDS)
TRAIN_RECORDS = tuple(config.TRAIN_RECORDS)


def _assert_partition(ids):
    assert len(DS1) == 23 and len(DS2) == 21
    assert len(TRAIN_RECORDS) == 18 and len(VAL_RECORDS) == 5
    assert any({201, 202} <= set(pool) for pool in (TRAIN_RECORDS, VAL_RECORDS, DS2))
    assert set(TRAIN_RECORDS) | set(VAL_RECORDS) == set(DS1)
    assert not set(TRAIN_RECORDS) & set(VAL_RECORDS)
    assert not set(DS1) & set(DS2)
    assert not set(DS1 + DS2) & set(config.EXCLUDED_PACED_RECORDS)
    required = DS1 + DS2
    missing_raw = [rid for rid in required
                   if not all(os.path.exists(os.path.join(config.DATA_RAW_DIR, f"{rid}{ext}"))
                              for ext in (".hea", ".dat", ".atr"))]
    if missing_raw:
        raise FileNotFoundError(f"Missing required WFDB files for records: {missing_raw}")
    available = set(ids.tolist())
    missing = sorted(set(DS1 + DS2) - available)
    if missing:
        raise FileNotFoundError(f"Processed data is missing required records: {missing}")


def main():
    path = config.DATA_DIR
    X = torch.load(os.path.join(path, "X_beats.pt"), map_location="cpu", weights_only=True)
    y = torch.load(os.path.join(path, "y_labels.pt"), map_location="cpu", weights_only=True)
    rid = torch.load(os.path.join(path, "record_ids.pt"), map_location="cpu", weights_only=True)
    if X.ndim != 3 or X.shape[-1] != config.INPUT_DIM:
        raise ValueError(f"Expected (beats,time,{config.INPUT_DIM}), got {tuple(X.shape)}")
    ids = rid.numpy()
    _assert_partition(ids)
    subsets = {
        "train": np.flatnonzero(np.isin(ids, TRAIN_RECORDS)),
        "val": np.flatnonzero(np.isin(ids, VAL_RECORDS)),
        "test": np.flatnonzero(np.isin(ids, DS2)),
    }
    assert tuple(sorted(set(ids[subsets["train"]].tolist()))) == tuple(sorted(TRAIN_RECORDS))
    assert tuple(sorted(set(ids[subsets["val"]].tolist()))) == tuple(sorted(VAL_RECORDS))
    assert tuple(sorted(set(ids[subsets["test"]].tolist()))) == tuple(sorted(DS2))

    scaler = StandardScaler().fit(X[subsets["train"]].numpy().reshape(-1, config.INPUT_DIM))
    torch.save({
        "mean": torch.tensor(scaler.mean_, dtype=torch.float32),
        "scale": torch.tensor(scaler.scale_, dtype=torch.float32),
        "feature_names": [f"morph_{i}" for i in range(192)] + [
            "pre_rr_1", "pre_rr_2", "pre_rr_3", "pre_rr_4",
            "pre_rr_ratio_5", "pre_rr_ratio_10", "rr_diff_1", "rr_std_5"],
        "fit_records": list(TRAIN_RECORDS),
        "fit_split": "DS1_train",
    }, os.path.join(path, "feature_scaler.pt"))
    for split, idx in subsets.items():
        scaled = scaler.transform(X[idx].numpy().reshape(-1, config.INPUT_DIM)).reshape(X[idx].shape)
        torch.save(torch.from_numpy(scaled.astype(np.float32)), os.path.join(path, f"X_{split}.pt"))
        torch.save(y[idx].long(), os.path.join(path, f"y_{split}.pt"))
        torch.save(rid[idx].long(), os.path.join(path, f"record_ids_{split}.pt"))
        print(f"{split}: {len(idx):,} beats from {sorted(set(ids[idx].tolist()))}")

    os.makedirs(os.path.join(ROOT, "outputs", "tables"), exist_ok=True)
    summary = []
    for split, idx in subsets.items():
        split_ids = sorted(set(ids[idx].tolist()))
        counts = torch.bincount(y[idx], minlength=config.NUM_CLASSES).tolist()
        summary.append({"split": split, "records": split_ids, "record_count": len(split_ids),
                        "patient_count": len(split_ids) - int({201, 202} <= set(split_ids)), "beats": int(len(idx)),
                        "N": counts[0], "S": counts[1], "V": counts[2], "F": counts[3]})
    payload = {
        "metadata": {
            "standard": "ANSI/AAMI EC57 non-paced 44-record benchmark",
            "reference": "de Chazal et al. (2004)",
            "split_type": "patient-disjoint adjusted DS1/DS2; validation carved from DS1",
            "excluded_paced_records": list(config.EXCLUDED_PACED_RECORDS),
            "shared_subject_caveat": "MIT-BIH records 201 and 202 originate from the same subject and are grouped in validation.",
            "validation_records": list(VAL_RECORDS),
        },
        "splits": summary,
    }
    with open(os.path.join(ROOT, "outputs", "tables", "aami_split_counts.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    with open(os.path.join(ROOT, "outputs", "tables", "aami_split_counts.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=("split", "records", "record_count", "patient_count", "beats", "N", "S", "V", "F"))
        w.writeheader()
        for row in summary:
            row = row.copy(); row["records"] = " ".join(map(str, row["records"])); w.writerow(row)


if __name__ == "__main__":
    main()
