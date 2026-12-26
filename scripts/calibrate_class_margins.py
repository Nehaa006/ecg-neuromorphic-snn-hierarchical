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
                            weight_decay=config.WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="min", factor=config.LR_SCHEDULER_FACTOR,
        patience=config.LR_SCHEDULER_PATIENCE)
    model.train()
    best_state = None
    best_loss = float("inf")
    stale_epochs = 0
    for _ in range(epochs):
        epoch_loss = 0.0
        epoch_count = 0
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
            epoch_loss += loss.item() * len(yb)
            epoch_count += len(yb)
        epoch_loss /= max(epoch_count, 1)
        scheduler.step(epoch_loss)
        if epoch_loss < best_loss - 1e-4:
            best_loss = epoch_loss
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= config.EARLY_STOPPING_PATIENCE:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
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

    tier1_best = None
    tier2_best = None
    gates = np.asarray(config.CALIBRATION_GATE_GRID, dtype=float)
    sv_margins = np.asarray(config.CALIBRATION_SV_MARGIN_GRID, dtype=float)
    f_margins = np.asarray(config.CALIBRATION_F_MARGIN_GRID, dtype=float)
    np.savez_compressed(os.path.join(ROOT, "outputs", "tables", "ds1_oof_predictions.npz"),
                        p1=p1_oof, p2=p2_oof, y=y.numpy(), record_ids=groups)
    y_np = y.numpy()
    for gate in gates:
        routed = p1_oof[:, 1] >= gate
        for s in sv_margins:
            for v in sv_margins:
                for f in f_margins:
                    margin_values = np.asarray([s, v, f], dtype=np.float32)
                    adjusted_scores = p2_oof + margin_values[None, :]
                    cls = adjusted_scores.argmax(1) + 1
                    pred = np.where(routed & (adjusted_scores.max(1) >= config.CALIBRATION_STAGE2_CONF_THRESHOLD), cls, 0)
                    cm = np.zeros((4, 4), dtype=np.int64)
                    np.add.at(cm, (y_np, pred), 1)
                    tp = np.diag(cm).astype(np.float64)
                    support = cm.sum(axis=1).astype(np.float64)
                    predicted = cm.sum(axis=0).astype(np.float64)
                    recalls = np.divide(tp, support, out=np.zeros(4), where=support > 0)
                    precisions = np.divide(tp, predicted, out=np.zeros(4), where=predicted > 0)
                    f1s = np.divide(2 * precisions * recalls, precisions + recalls,
                                    out=np.zeros(4), where=(precisions + recalls) > 0)
                    score = float(f1s.mean())
                    candidate = (score, gate, s, v, f, pred, recalls, f1s)
                    tier1_key = (config.CALIBRATION_OBJECTIVE_V_F1_WEIGHT * candidate[7][2] +
                                 config.CALIBRATION_OBJECTIVE_S_F1_WEIGHT * candidate[7][1] +
                                 config.CALIBRATION_OBJECTIVE_F_F1_WEIGHT * candidate[7][3],
                                 candidate[0])
                    tier2_key = (candidate[7][2] + candidate[7][1], candidate[0])
                    if (recalls[0] >= config.CALIBRATION_TIER1_MIN_N_RECALL and
                            recalls[2] >= config.CALIBRATION_TIER1_MIN_V_RECALL and
                            recalls[1] >= config.CALIBRATION_TIER1_MIN_S_RECALL and
                            (tier1_best is None or tier1_key > tier1_best[0])):
                        tier1_best = (tier1_key, candidate)
                    if (recalls[0] >= config.CALIBRATION_TIER2_MIN_N_RECALL and
                            recalls[1] >= config.CALIBRATION_TIER2_MIN_S_RECALL and
                            (tier2_best is None or tier2_key > tier2_best[0])):
                        tier2_best = (tier2_key, candidate)
    if tier1_best is not None:
        tier, fallback_used, best = 1, False, tier1_best[1]
    elif tier2_best is not None:
        tier, fallback_used, best = 2, True, tier2_best[1]
    else:
        raise RuntimeError("No DS1 OOF candidate satisfies the hard N/S recall floors; thresholds cannot be written safely.")
    score, gate, s, v, f, pred, recalls, f1s = best
    report = classification_report(y_np, pred, labels=[0, 1, 2, 3], output_dict=True, zero_division=0)
    selection = (f"5-fold GroupKFold OOF DS1 calibration; selected Tier {tier}; "
                 "objective weights "
                 f"V/S/F={config.CALIBRATION_OBJECTIVE_V_F1_WEIGHT}/"
                 f"{config.CALIBRATION_OBJECTIVE_S_F1_WEIGHT}/"
                 f"{config.CALIBRATION_OBJECTIVE_F_F1_WEIGHT}")
    if fallback_used:
        selection += "; fallback minimizes clinical recall-floor deficit after N floor"
    thresholds = {"stage1_threshold": float(gate), "stage2_conf_threshold": config.CALIBRATION_STAGE2_CONF_THRESHOLD,
                  "stage2_class_margins": {"S": float(s), "V": float(v), "F": float(f)},
                  "ds1_oof_macro_f1": float(score),
                  "selection": selection,
                   "recall_constraints_met": tier == 1,
                  "fallback_used": fallback_used,
                   "selected_tier": tier,
                  "selected_recalls": {"N": float(recalls[0]), "S": float(recalls[1]),
                                       "V": float(recalls[2]), "F": float(recalls[3])},
                  "selected_f1": {"N": float(f1s[0]), "S": float(f1s[1]),
                                   "V": float(f1s[2]), "F": float(f1s[3])},
                  "used_ds2_for_selection": False, "folds": fold_rows,
                  "calibration_records": list(config.DS1_RECORDS)}
    os.makedirs(os.path.join(ROOT, "outputs", "tables"), exist_ok=True)
    with open(os.path.join(ROOT, "outputs", "tables", "thresholds_validation.json"), "w", encoding="utf-8") as f: json.dump(thresholds, f, indent=2)
    with open(os.path.join(ROOT, "outputs", "tables", "stage2_class_margin_validation.json"), "w", encoding="utf-8") as f:
        json.dump({"macro_f1": float(score), "accuracy": float(accuracy_score(y.numpy(), pred)),
                   "classes": {n: {"precision": report[str(i)]["precision"], "recall": report[str(i)]["recall"], "f1": report[str(i)]["f1-score"], "support": report[str(i)]["support"]} for i, n in enumerate(("N", "S", "V", "F"))},
                   "fallback_used": fallback_used, "selected_recalls": thresholds["selected_recalls"],
                   "used_ds2_for_selection": False, "folds": fold_rows}, f, indent=2)

    print(json.dumps(thresholds, indent=2))


if __name__ == "__main__":
    main()
