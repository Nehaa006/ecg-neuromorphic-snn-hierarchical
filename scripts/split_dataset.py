"""Patient-disjoint DS1 train/validation and DS2 test split; scaler fits train only."""
import os
import sys
import csv
import json
import numpy as np
import torch
from sklearn.preprocessing import StandardScaler

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
import config

# Canonical de Chazal/AAMI DS1/DS2 lists. PhysioNet notes that records 201/202
# are the same subject, so 202 is moved from DS2 into DS1 to keep that subject
# wholly on the training side and preserve a patient-independent test.
DS1 = (101,106,108,109,112,114,115,116,118,119,122,124,201,203,205,207,208,209,215,220,223,230,202)
DS2 = (100,103,105,111,113,117,121,123,200,210,212,213,214,219,221,222,228,231,232,233,234)
# Held-out DS1 validation patients; records 201/202 stay together. Record 208,
# which contains most DS1 fusion beats, remains in training.
VAL_RECORDS = (109, 114, 201, 202, 205)

def main():
    path = config.DATA_DIR
    X = torch.load(os.path.join(path, "X_beats.pt"), map_location="cpu", weights_only=True)
    y = torch.load(os.path.join(path, "y_labels.pt"), map_location="cpu", weights_only=True)
    rid = torch.load(os.path.join(path, "record_ids.pt"), map_location="cpu", weights_only=True)
    if X.ndim != 3 or X.shape[-1] != config.INPUT_DIM:
        raise ValueError(f"Expected (beats,time,{config.INPUT_DIM}), got {tuple(X.shape)}")
    ids = rid.numpy()
    train_records = sorted(set(DS1) - set(VAL_RECORDS))
    subsets = {
        "train": np.flatnonzero(np.isin(ids, train_records)),
        "val": np.flatnonzero(np.isin(ids, VAL_RECORDS)),
        "test": np.flatnonzero(np.isin(ids, DS2)),
    }
    requested = {"train": train_records, "val": VAL_RECORDS, "test": DS2}
    for k, records in requested.items():
        missing = sorted(set(records) - set(ids[subsets[k]].tolist()))
        if missing:
            print(f"WARNING: requested {k} records absent from source data: {missing}")
        if not len(subsets[k]):
            raise RuntimeError(f"No beats available for {k} split")
    scaler = StandardScaler().fit(X[subsets["train"]].numpy().reshape(-1, config.INPUT_DIM))
    torch.save({"mean": torch.tensor(scaler.mean_, dtype=torch.float32),
                "scale": torch.tensor(scaler.scale_, dtype=torch.float32),
                "feature_names": [f"morph_{i}" for i in range(192)] + ["pre_rr","post_rr","local_avg_rr","pre_avg_rr_ratio"],
                "fit_records": train_records}, os.path.join(path, "feature_scaler.pt"))
    for split, idx in subsets.items():
        scaled = scaler.transform(X[idx].numpy().reshape(-1, config.INPUT_DIM)).reshape(X[idx].shape)
        torch.save(torch.from_numpy(scaled.astype(np.float32)), os.path.join(path, f"X_{split}.pt"))
        torch.save(y[idx].long(), os.path.join(path, f"y_{split}.pt"))
        torch.save(rid[idx].long(), os.path.join(path, f"record_ids_{split}.pt"))
        print(f"{split}: {len(idx):,} beats from {sorted(set(ids[idx].tolist()))}")
    print(f"Scaler fitted only on available DS1 train records: {sorted(set(ids[subsets['train']].tolist()))}")
    os.makedirs(os.path.join("outputs","tables"),exist_ok=True)
    summary=[]
    for split,idx in subsets.items():
        split_ids=sorted(set(ids[idx].tolist())); counts=torch.bincount(y[idx],minlength=4).tolist()
        patient_keys={"201/202" if r in (201,202) else str(r) for r in split_ids}
        summary.append({"split":split,"records":split_ids,"record_count":len(split_ids),
                        "patient_count":len(patient_keys),"beats":int(len(idx)),
                        "N":counts[0],"S":counts[1],"V":counts[2],"F":counts[3]})
    with open(os.path.join("outputs","tables","aami_split_counts.json"),"w",encoding="utf-8") as f: json.dump(summary,f,indent=2)
    with open(os.path.join("outputs","tables","aami_split_counts.csv"),"w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=("split","records","record_count","patient_count","beats","N","S","V","F"));w.writeheader()
        for row in summary:
            row=row.copy();row["records"]=" ".join(map(str,row["records"]));w.writerow(row)
    import matplotlib.pyplot as plt
    names=[r["split"] for r in summary]; xs=np.arange(4); width=.23
    fig,ax=plt.subplots(figsize=(8,4.5))
    for i,label in enumerate(("N","S","V","F")):
        ax.bar(np.arange(len(summary))+(i-1.5)*width,[r[label] for r in summary],width,label=label)
    ax.set_xticks(np.arange(len(summary)),names);ax.set_ylabel("Beat count");ax.set_title("AAMI beat counts by patient split");ax.legend(ncol=4);ax.grid(axis="y",alpha=.25);fig.tight_layout();fig.savefig(os.path.join("outputs","plots","aami_split_class_counts.png"),dpi=160);plt.close(fig)

if __name__ == "__main__": main()
