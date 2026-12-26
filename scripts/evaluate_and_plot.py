"""Evaluate the canonical pipeline on DS2 and export publication metrics."""
import json
import csv
import os
import random
import sys

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_recall_curve, roc_auc_score, roc_curve)

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
import config
from src.models.rmlp_snn import RecurrentLIFSNN
from src.decision import decide

plt.rcParams.update({
    "figure.dpi": 300, "savefig.dpi": 300, "axes.labelsize": 12,
    "axes.titlesize": 13, "xtick.labelsize": 11, "ytick.labelsize": 11,
    "legend.fontsize": 10, "savefig.bbox": "tight",
})

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
PLOTS = os.path.join("outputs", "plots")
TABLES = os.path.join("outputs", "tables")
NAMES = ["N", "S", "V", "F"]


def seed_everything():
    random.seed(config.SEED); np.random.seed(config.SEED); torch.manual_seed(config.SEED)
    torch.cuda.manual_seed_all(config.SEED)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False


def load_model(path, nout):
    ckpt = torch.load(path, map_location=DEVICE, weights_only=True)
    state = ckpt.get("model_state_dict", ckpt)
    arch = ckpt.get("architecture", {})
    model = RecurrentLIFSNN(in_features=config.INPUT_DIM, out_features=nout,
                            time_steps=config.TIME_STEPS, **arch).to(DEVICE)
    model.load_state_dict(state); model.eval()
    return model


def _thresholds():
    path = os.path.join(TABLES, "thresholds_validation.json")
    if not os.path.exists(path):
        raise FileNotFoundError("Run scripts/calibrate_class_margins.py before evaluation")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _predict(X, s1, s2, thresholds, collect_activity=False):
    pred = np.zeros(len(X), dtype=np.int64); probs = np.zeros((len(X), 4), dtype=np.float64)
    activity = {"stage1_recurrent": [], "stage1_hidden": [], "stage2_recurrent": [], "stage2_hidden": [],
                "stage2_routed": 0, "input_active": []}
    margins = thresholds["stage2_class_margins"]
    t1 = float(thresholds["stage1_threshold"])
    with torch.no_grad():
        for start in range(0, len(X), 256):
            xb = X[start:start + 256].to(DEVICE)
            o1, r1, a1 = s1(xb, return_activity=True)
            p1 = F.softmax(o1, 1); route = p1[:, 1] >= t1
            o2, _, a2 = s2(xb, return_activity=True)
            p2 = F.softmax(o2, 1)
            batch_probs = torch.cat((p1[:, :1], p1[:, 1:2] * p2), dim=1)
            pred[start:start + len(xb)] = decide(p1, p2, thresholds).cpu().numpy()
            activity["stage1_recurrent"].append(float(a1["recurrent"].mean().cpu()))
            activity["stage1_hidden"].append(float(a1["hidden"].mean().cpu()))
            activity["input_active"].append(float((xb.abs() > 1e-8).float().mean().cpu()))
            if route.any():
                activity["stage2_routed"] += int(route.sum())
                activity["stage2_recurrent"].append(float(a2["recurrent"].mean().cpu()))
                activity["stage2_hidden"].append(float(a2["hidden"].mean().cpu()))
            probs[start:start + len(xb)] = batch_probs.cpu().numpy()
    activity["stage1_recurrent"] = float(np.mean(activity["stage1_recurrent"]))
    activity["stage1_hidden"] = float(np.mean(activity["stage1_hidden"]))
    activity["stage2_recurrent"] = float(np.mean(activity["stage2_recurrent"])) if activity["stage2_recurrent"] else 0.0
    activity["stage2_hidden"] = float(np.mean(activity["stage2_hidden"])) if activity["stage2_hidden"] else 0.0
    activity["input_active"] = float(np.mean(activity["input_active"]))
    activity["stage1_early_exit_rate"] = float(1.0 - activity["stage2_routed"] / max(len(X), 1))
    return pred, probs, activity


def _pack(y, pred, present_only=False):
    r = classification_report(y, pred, labels=range(4), target_names=NAMES, output_dict=True, zero_division=0)
    present = [int(label) for label in np.unique(y)]
    macro_keys = [NAMES[label] for label in present] if present_only else ["macro avg"]
    macro_precision = float(np.mean([r[name]["precision"] for name in macro_keys])) if present_only else float(r["macro avg"]["precision"])
    macro_recall = float(np.mean([r[name]["recall"] for name in macro_keys])) if present_only else float(r["macro avg"]["recall"])
    macro_f1 = float(np.mean([r[name]["f1-score"] for name in macro_keys])) if present_only else float(f1_score(y, pred, labels=range(4), average="macro", zero_division=0))
    return {"accuracy": float(accuracy_score(y, pred)),
            "macro_f1": macro_f1,
            "macro_precision": macro_precision,
            "macro_sensitivity": macro_recall,
            "classes": {n: {"precision": float(r[n]["precision"]), "recall": float(r[n]["recall"]),
                            "f1": float(r[n]["f1-score"]), "support": int(r[n]["support"])} for n in NAMES},
            "confusion": confusion_matrix(y, pred, labels=range(4)).tolist()}


def plot_training_curves():
    path = os.path.join("outputs", "training_history.pt")
    if not os.path.exists(path):
        return
    history = torch.load(path, map_location="cpu", weights_only=False)
    stages = {k: history[k] for k in ("stage1", "stage2")
              if isinstance(history.get(k), dict) and "train_loss" in history[k]}
    if set(stages) != {"stage1", "stage2"}:
        raise RuntimeError("training_history.pt must contain canonical stage1 and stage2 histories")
    fig, axes = plt.subplots(2, 1, figsize=(10, 8), constrained_layout=True)
    for name, values in stages.items():
        if values.get("best_epoch") is None:
            raise RuntimeError(f"training_history.pt has no best_epoch for {name}")
        best_epoch = int(values["best_epoch"])
        x = np.arange(1, len(values["train_loss"]) + 1)
        axes[0].plot(x, values["train_loss"], label=f"{name} train")
        axes[0].plot(x, values["val_loss"], "--", label=f"{name} validation")
        if "val_macro_f1" in values:
            axes[1].plot(x, values["val_macro_f1"], label=f"{name} validation macro-F1")
        for ax in axes:
            ax.axvline(best_epoch, color="black", linestyle="--", alpha=0.7,
                       label=f"{name} best epoch {best_epoch}")
    axes[0].set_title("Training and validation loss"); axes[1].set_title("Validation macro-F1")
    for ax in axes: ax.set_xlabel("Epoch"); ax.grid(alpha=0.3); ax.legend()
    fig.savefig(os.path.join(PLOTS, "training_curves.png")); plt.close(fig)


def _activity_metrics(activity, s1, s2):
    s1_in = config.INPUT_DIM; s1_rec = config.STAGE1_HIDDEN[1]; s1_hid = config.STAGE1_HIDDEN[2]
    s2_in = config.INPUT_DIM; s2_rec = config.STAGE2_HIDDEN[1]; s2_hid = config.STAGE2_HIDDEN[2]
    s1_ann = config.TIME_STEPS * (s1_in * config.STAGE1_HIDDEN[0] + config.STAGE1_HIDDEN[0] * s1_rec + s1_rec * s1_hid + s1_hid * 2)
    s2_ann = config.TIME_STEPS * (s2_in * config.STAGE2_HIDDEN[0] + config.STAGE2_HIDDEN[0] * s2_rec + s2_rec * s2_hid + s2_hid * 3)
    s1_sop = config.TIME_STEPS * (s1_in * config.STAGE1_HIDDEN[0] * activity["input_active"] +
                                  s1_rec * config.STAGE1_HIDDEN[0] * activity["stage1_recurrent"] +
                                  s1_rec * s1_hid * activity["stage1_recurrent"] + s1_hid * 2 * activity["stage1_hidden"])
    s2_sop = config.TIME_STEPS * (s2_in * config.STAGE2_HIDDEN[0] * activity["input_active"] +
                                  s2_rec * config.STAGE2_HIDDEN[0] * activity["stage2_recurrent"] +
                                  s2_rec * s2_hid * activity["stage2_recurrent"] + s2_hid * 3 * activity["stage2_hidden"])
    routed = 1.0 - activity["stage1_early_exit_rate"]
    return {"stage1": {"recurrent_firing_rate_percent": 100 * activity["stage1_recurrent"], "hidden_firing_rate_percent": 100 * activity["stage1_hidden"]},
            "stage2": {"recurrent_firing_rate_percent": 100 * activity["stage2_recurrent"], "hidden_firing_rate_percent": 100 * activity["stage2_hidden"]},
            "stage1_early_exit_rate_percent": 100 * activity["stage1_early_exit_rate"],
            "average_sops_per_beat": float(s1_sop + routed * s2_sop),
            "equivalent_ann_macs_per_beat": int(s1_ann + routed * s2_ann),
            "sop_reduction_percent": float(100 * (1 - (s1_sop + routed * s2_sop) / max(s1_ann + routed * s2_ann, 1)))}


def evaluate():
    seed_everything(); os.makedirs(PLOTS, exist_ok=True); os.makedirs(TABLES, exist_ok=True)
    thresholds = _thresholds()
    X = torch.load(os.path.join(config.DATA_DIR, "X_test.pt"), weights_only=True)
    y = torch.load(os.path.join(config.DATA_DIR, "y_test.pt"), weights_only=True).numpy()
    rid = torch.load(os.path.join(config.DATA_DIR, "record_ids_test.pt"), weights_only=True).numpy()
    s1 = load_model(os.path.join(config.CHECKPOINT_DIR, "stage1_binary_snn.pth"), 2)
    s2 = load_model(os.path.join(config.CHECKPOINT_DIR, "stage2_arrhythmia_snn.pth"), 3)
    pred, probs, activity = _predict(X, s1, s2, thresholds)
    pooled = _pack(y, pred)
    per_record = {}
    rows = []
    for record in sorted(np.unique(rid)):
        m = rid == record; row = _pack(y[m], pred[m], present_only=True); per_record[str(int(record))] = row
        rows.append({"macro_f1": row["macro_f1"], "macro_sensitivity": row["macro_sensitivity"],
                     "macro_precision": row["macro_precision"],
                     **{f"{n}_f1": (row["classes"][n]["f1"] if row["classes"][n]["support"] > 0 else np.nan) for n in NAMES}})
    rows = {key: np.asarray([row[key] for row in rows]) for key in rows[0]}
    def _nanmean(values):
        return float(np.nanmean(values)) if np.isfinite(values).any() else None
    def _nanstd(values):
        valid = values[np.isfinite(values)]
        return float(np.std(valid, ddof=1)) if len(valid) > 1 else 0.0 if len(valid) == 1 else None
    record_summary = {"records": per_record,
                      "mean": {key: _nanmean(values) for key, values in rows.items()},
                      "std": {key: _nanstd(values) for key, values in rows.items()}}
    metrics = {"DS2_test": pooled, "per_record": record_summary, "thresholds": thresholds}
    with open(os.path.join(TABLES, "ds2_final_metrics.json"), "w", encoding="utf-8") as f: json.dump(metrics, f, indent=2)
    cm = np.asarray(pooled["confusion"], dtype=np.int64)
    total = int(cm.sum())
    clinical = {}
    for name, index in (("SVEB", 1), ("VEB", 2)):
        tp = int(cm[index, index]); fn = int(cm[index, :].sum() - tp)
        fp = int(cm[:, index].sum() - tp); tn = total - tp - fn - fp
        sensitivity = tp / max(tp + fn, 1); precision = tp / max(tp + fp, 1)
        fpr = fp / max(fp + tn, 1); f1 = 2 * precision * sensitivity / max(precision + sensitivity, 1e-12)
        clinical[name] = {"sensitivity": sensitivity, "precision_positive_predictivity": precision,
                          "false_positive_rate": fpr, "f1": f1, "support": tp + fn}
    with open(os.path.join(TABLES, "aami_clinical_metrics.tex"), "w", encoding="utf-8") as f:
        f.write("\\begin{tabular}{lrrrrr}\\hline Class & Sensitivity & Positive Predictivity & False Positive Rate & F1 & Support \\\\\n")
        for name in ("VEB", "SVEB"):
            item = clinical[name]
            f.write(f"{name} & {item['sensitivity']:.4f} & {item['precision_positive_predictivity']:.4f} & {item['false_positive_rate']:.4f} & {item['f1']:.4f} & {item['support']} \\\\\n")
        f.write("\\hline\\end{tabular}\n")
    with open(os.path.join(TABLES, "ds2_final_metrics.tex"), "w", encoding="utf-8") as f:
        f.write("\\begin{tabular}{lrrrr}\\hline Class & Precision & Sensitivity & F1 & Support \\\\\n")
        for name in NAMES:
            item = pooled["classes"][name]
            f.write(f"{name} & {item['precision']:.4f} & {item['recall']:.4f} & {item['f1']:.4f} & {item['support']} \\\\\n")
        f.write("\\hline\\end{tabular}\n")
    activity_out = _activity_metrics(activity, s1, s2)
    with open(os.path.join(TABLES, "neuromorphic_activity_metrics.json"), "w", encoding="utf-8") as f: json.dump(activity_out, f, indent=2)
    with open(os.path.join(TABLES, "neuromorphic_activity_metrics.tex"), "w", encoding="utf-8") as f:
        f.write("\\begin{tabular}{lr}\\hline Metric & Value \\\\\n")
        for k, v in (("Stage 1 early exit (\\%)", activity_out["stage1_early_exit_rate_percent"]), ("Average SOPs/beat", activity_out["average_sops_per_beat"]), ("Equivalent ANN MACs/beat", activity_out["equivalent_ann_macs_per_beat"]), ("SOP reduction (\\%)", activity_out["sop_reduction_percent"])):
            f.write(f"{k} & {v:.3f} \\\\\n")
        f.write("\\hline\\end{tabular}\n")
    plt.figure(figsize=(7, 6)); sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=NAMES, yticklabels=NAMES); plt.xlabel("Predicted"); plt.ylabel("True"); plt.tight_layout(); plt.savefig(os.path.join(PLOTS, "confusion_matrix.png")); plt.close()
    row_totals = cm.sum(axis=1, keepdims=True)
    normalized_cm = np.divide(cm, row_totals, out=np.zeros_like(cm, dtype=float), where=row_totals > 0)
    for filename, matrix, fmt in (("ds2_confusion_matrix_raw.csv", cm, "%d"),
                                   ("ds2_confusion_matrix_normalized.csv", normalized_cm, "%.6f")):
        np.savetxt(os.path.join(TABLES, filename), matrix, delimiter=",", fmt=fmt,
                   header=",".join(NAMES), comments="")
    with open(os.path.join(TABLES, "ds2_final_metrics.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=("class", "precision", "recall", "f1", "support"))
        writer.writeheader()
        for name, values in pooled["classes"].items(): writer.writerow({"class": name, **values})
    plt.figure(figsize=(7, 6)); sns.heatmap(normalized_cm, annot=True, fmt=".3f", vmin=0, vmax=1, cmap="Blues", xticklabels=NAMES, yticklabels=NAMES); plt.xlabel("Predicted"); plt.ylabel("True"); plt.tight_layout(); plt.savefig(os.path.join(PLOTS, "confusion_matrix_normalized.png")); plt.close()
    yhot = np.eye(4)[y]
    plt.figure(figsize=(7, 6))
    for i, name in enumerate(NAMES):
        precision, recall, _ = precision_recall_curve(yhot[:, i], probs[:, i])
        plt.plot(recall, precision, label=name)
    plt.xlabel("Recall"); plt.ylabel("Precision"); plt.title("DS2 precision-recall curves"); plt.legend(); plt.grid(alpha=.3); plt.tight_layout(); plt.savefig(os.path.join(PLOTS, "precision_recall_curves.png")); plt.close()
    for i, name in enumerate(NAMES):
        fpr, tpr, _ = roc_curve(yhot[:, i], probs[:, i]); plt.plot(fpr, tpr, label=f"{name} AUC={roc_auc_score(yhot[:, i], probs[:, i]):.3f}")
    plt.plot([0, 1], [0, 1], "k--"); plt.xlabel("False-positive rate"); plt.ylabel("True-positive rate"); plt.legend(); plt.grid(alpha=.3); plt.tight_layout(); plt.savefig(os.path.join(PLOTS, "roc_auc_curves.png")); plt.close()
    with open(os.path.join(TABLES, "aami_split_counts.json"), encoding="utf-8") as f:
        split_payload = json.load(f)
    split_rows = {row["split"]: row for row in split_payload["splits"]}
    split_names = ["train", "val", "test"]
    counts = np.asarray([[split_rows[split][name] for name in NAMES] for split in split_names])
    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(NAMES)); width = 0.24
    for index, split in enumerate(split_names):
        ax.bar(x + (index - 1) * width, counts[index], width, label=split)
    ax.set_xticks(x, NAMES); ax.set_ylabel("Beat count"); ax.set_title("AAMI split class counts"); ax.legend(); ax.grid(axis="y", alpha=.25); fig.tight_layout(); fig.savefig(os.path.join(PLOTS, "aami_split_class_counts.png")); plt.close(fig)
    plot_training_curves()
    print(json.dumps({"DS2": pooled, "clinical": clinical, "per_record_mean_f1": record_summary["mean"], "per_record_std_f1": record_summary["std"], "activity": activity_out}, indent=2))


if __name__ == "__main__":
    evaluate()
