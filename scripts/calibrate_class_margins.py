"""Record-grouped out-of-fold calibration and final DS1 refit."""
import json
import os
import random
import sys

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, accuracy_score, f1_score
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
import config
from src.models.rmlp_snn import RecurrentLIFSNN
from src.training.loss import WeightedFocalLoss

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def _arch(stage):
    hidden = config.STAGE1_HIDDEN if stage == 1 else config.STAGE2_HIDDEN
    return {"proj_features": hidden[0], "recurrent_features": hidden[1],
            "hidden_features": hidden[2], "dropout_p": config.MODEL_DROPOUT}


def fit_model(X, y, stage, epochs, seed):
    seed_everything(seed)
    if stage == 1:
        target = (y != 0).long(); out_dim = 2
    else:
        mask = y != 0; X, target = X[mask], y[mask] - 1; out_dim = 3
    counts = torch.bincount(target, minlength=out_dim).float()
    weights = (len(target) / (out_dim * counts)).clamp(config.WEIGHT_CLIP_MIN, config.WEIGHT_CLIP_MAX)
    priors = counts / counts.sum() if stage == 2 else None
    criterion = WeightedFocalLoss(
        weights.to(DEVICE),
        gamma=config.STAGE2_FOCAL_GAMMA if stage == 2 else config.FOCAL_GAMMA,
        class_priors=priors.to(DEVICE) if priors is not None else None,
        logit_adjustment_tau=config.LOGIT_ADJUSTMENT_TAU if stage == 2 else 0.0,
    )
    dataset = TensorDataset(X, target)
    if stage == 2:
        sampler = WeightedRandomSampler(torch.sqrt(1.0 / counts)[target].double(), len(target), replacement=True)
        loader = DataLoader(dataset, batch_size=config.BATCH_SIZE, sampler=sampler)
    else:
        loader = DataLoader(dataset, batch_size=config.BATCH_SIZE, shuffle=True)
    model = RecurrentLIFSNN(in_features=config.INPUT_DIM, out_features=out_dim,
                            time_steps=config.TIME_STEPS, **_arch(stage)).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=min(config.LEARNING_RATE, 3e-4) if stage == 2 else config.LEARNING_RATE,
                            weight_decay=2e-2 if stage == 2 else max(config.WEIGHT_DECAY, 1e-3))
    model.train()
    for _ in range(epochs):
        for xb, yb in loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            if stage == 2:
                lam = float(np.random.beta(config.STAGE2_MIXUP_ALPHA, config.STAGE2_MIXUP_ALPHA))
                perm = torch.randperm(len(xb), device=DEVICE)
                xb = lam * xb + (1.0 - lam) * xb[perm]
                logits, spike_rate = model(xb)
                loss = lam * criterion(logits, yb) + (1.0 - lam) * criterion(logits, yb[perm])
                loss = loss + config.LAMBDA_SPARSITY * torch.square(spike_rate - config.TARGET_FIRING_RATE)
            else:
                logits, _ = model(xb); loss = criterion(logits, yb)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step()
    model.eval()
    return model, priors


def predict(model, X):
    out = []
    with torch.no_grad():
        for start in range(0, len(X), 256):
            logits, _ = model(X[start:start + 256].to(DEVICE)); out.append(F.softmax(logits, 1).cpu().numpy())
    return np.concatenate(out)


def _save_final_model(model, stage, priors, epochs):
    os.makedirs(config.CHECKPOINT_DIR, exist_ok=True)
    name = "stage1_binary_snn.pth" if stage == 1 else "stage2_arrhythmia_snn.pth"
    torch.save({"model_state_dict": model.state_dict(), "stage": stage,
                "input_dim": config.INPUT_DIM, "out_features": 2 if stage == 1 else 3,
                "architecture": _arch(stage), "seed": config.SEED,
                "fit_records": list(config.DS1_RECORDS), "epochs": epochs,
                "class_priors": priors.tolist() if priors is not None else None},
               os.path.join(config.CHECKPOINT_DIR, name))


def main():
    seed_everything(config.SEED)
    raw_X = torch.load(os.path.join(config.DATA_DIR, "X_beats.pt"), weights_only=True)
    raw_y = torch.load(os.path.join(config.DATA_DIR, "y_labels.pt"), weights_only=True)
    raw_rid = torch.load(os.path.join(config.DATA_DIR, "record_ids.pt"), weights_only=True)
    ds1_mask = torch.isin(raw_rid, torch.tensor(config.DS1_RECORDS))
    X, y, groups = raw_X[ds1_mask], raw_y[ds1_mask], raw_rid[ds1_mask].numpy()
    cache_path = os.path.join(ROOT, "outputs", "tables", "ds1_oof_predictions.npz")
    cached = np.load(cache_path) if os.path.exists(cache_path) else None
    p1_oof = cached["p1"] if cached is not None else np.zeros((len(y), 2), dtype=np.float32)
    p2_oof = cached["p2"] if cached is not None else np.zeros((len(y), 3), dtype=np.float32)
    splitter = GroupKFold(n_splits=5)
    fold_rows = []
    if cached is not None:
        for fold, (train_idx, val_idx) in enumerate(splitter.split(X, y, groups), 1):
            fold_rows.append({"fold": fold, "train_records": sorted(set(groups[train_idx].tolist())),
                              "validation_records": sorted(set(groups[val_idx].tolist())), "predictions_cached": True})
    for fold, (train_idx, val_idx) in enumerate(splitter.split(X, y, groups), 1) if cached is None else []:
        fold_scaler = StandardScaler().fit(X[train_idx].numpy().reshape(-1, config.INPUT_DIM))
        Xtr = torch.from_numpy(fold_scaler.transform(X[train_idx].numpy().reshape(-1, config.INPUT_DIM)).reshape(X[train_idx].shape).astype(np.float32))
        Xva = torch.from_numpy(fold_scaler.transform(X[val_idx].numpy().reshape(-1, config.INPUT_DIM)).reshape(X[val_idx].shape).astype(np.float32))
        s1, _ = fit_model(Xtr, y[train_idx], 1, config.OOF_EPOCHS, config.SEED + fold)
        s2, _ = fit_model(Xtr, y[train_idx], 2, config.OOF_EPOCHS, config.SEED + 100 + fold)
        p1_oof[val_idx] = predict(s1, Xva)
        p2_oof[val_idx] = predict(s2, Xva)
        fold_rows.append({"fold": fold, "train_records": sorted(set(groups[train_idx].tolist())),
                          "validation_records": sorted(set(groups[val_idx].tolist()))})

    best = None
    best_fallback = None
    gates = np.round(np.arange(0.20, 0.81, 0.10), 2)
    sv_margins = np.round(np.arange(0.10, 0.71, 0.10), 2)
    f_margins = np.unique(np.r_[np.geomspace(1e-4, 0.02, 6), np.arange(0.04, 0.41, 0.06)]).round(5)
    np.savez_compressed(os.path.join(ROOT, "outputs", "tables", "ds1_oof_predictions.npz"),
                        p1=p1_oof, p2=p2_oof, y=y.numpy(), record_ids=groups)
    for gate in gates:
        routed = p1_oof[:, 1] >= gate
        for s in sv_margins:
            for v in sv_margins:
                for f in f_margins:
                    ratio = p2_oof / np.asarray([s, v, f])[None, :]
                    cls = ratio.argmax(1) + 1
                    pred = np.where(routed & (ratio.max(1) >= 1.0), cls, 0)
                    report = classification_report(y.numpy(), pred, labels=[0, 1, 2, 3], output_dict=True, zero_division=0)
                    recalls = [report[str(i)]["recall"] for i in range(4)]
                    score = f1_score(y.numpy(), pred, labels=[0, 1, 2, 3], average="macro", zero_division=0)
                    candidate = (score, gate, s, v, f, pred, report)
                    margin = min(recalls[0] - 0.90, recalls[1] - 0.30)
                    if best_fallback is None or (margin, score) > best_fallback[0]:
                        best_fallback = ((margin, score), candidate)
                    if margin >= 0 and (best is None or score > best[0]): best = candidate
    constraints_met = best is not None
    if best is None:
        best = best_fallback[1]
    score, gate, s, v, f, pred, report = best
    thresholds = {"stage1_threshold": float(gate), "stage2_conf_threshold": 0.0,
                  "stage2_class_margins": {"S": float(s), "V": float(v), "F": float(f)},
                  "ds1_oof_macro_f1": float(score), "selection": "5-fold GroupKFold OOF DS1 calibration; N recall >= 0.90, S recall >= 0.30; F unconstrained",
                  "recall_constraints_met": constraints_met,
                  "used_ds2_for_selection": False, "folds": fold_rows,
                  "calibration_records": list(config.DS1_RECORDS)}
    os.makedirs(os.path.join(ROOT, "outputs", "tables"), exist_ok=True)
    with open(os.path.join(ROOT, "outputs", "tables", "thresholds_validation.json"), "w", encoding="utf-8") as f: json.dump(thresholds, f, indent=2)
    with open(os.path.join(ROOT, "outputs", "tables", "stage2_class_margin_validation.json"), "w", encoding="utf-8") as f:
        json.dump({"macro_f1": float(score), "accuracy": float(accuracy_score(y.numpy(), pred)), "classes": {n: {"precision": report[str(i)]["precision"], "recall": report[str(i)]["recall"], "f1": report[str(i)]["f1-score"], "support": report[str(i)]["support"]} for i, n in enumerate(("N", "S", "V", "F"))}, "used_ds2_for_selection": False, "folds": fold_rows}, f, indent=2)

    # Final models are refit on every DS1 record. DS2 remains untouched.
    final_paths = [os.path.join(config.CHECKPOINT_DIR, "stage1_binary_snn.pth"),
                   os.path.join(config.CHECKPOINT_DIR, "stage2_arrhythmia_snn.pth")]
    if os.environ.get("FORCE_FINAL_REFIT") or not all(os.path.exists(p) for p in final_paths):
        Xtr = torch.load(os.path.join(config.DATA_DIR, "X_train.pt"), weights_only=True)
        ytr = torch.load(os.path.join(config.DATA_DIR, "y_train.pt"), weights_only=True)
        Xva = torch.load(os.path.join(config.DATA_DIR, "X_val.pt"), weights_only=True)
        yva = torch.load(os.path.join(config.DATA_DIR, "y_val.pt"), weights_only=True)
        Xfull, yfull = torch.cat((Xtr, Xva)), torch.cat((ytr, yva))
        final1, _ = fit_model(Xfull, yfull, 1, config.FINAL_FULL_EPOCHS_STAGE1, config.SEED)
        final2, priors = fit_model(Xfull, yfull, 2, config.FINAL_FULL_EPOCHS_STAGE2, config.SEED + 1)
        _save_final_model(final1, 1, None, config.FINAL_FULL_EPOCHS_STAGE1)
        _save_final_model(final2, 2, priors, config.FINAL_FULL_EPOCHS_STAGE2)
    print(json.dumps(thresholds, indent=2))


if __name__ == "__main__":
    main()
