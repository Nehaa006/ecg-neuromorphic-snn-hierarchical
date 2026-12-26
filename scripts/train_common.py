"""Shared focal-loss trainer for the two hierarchy stages."""
import os, sys, random
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler
from sklearn.metrics import f1_score

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path: sys.path.insert(0, ROOT)
import config
from src.models.rmlp_snn import RecurrentLIFSNN
from src.training.loss import WeightedFocalLoss

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def seed_everything(seed=config.SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)

def train(stage):
    seed_everything()
    if stage not in (1, 2): raise ValueError("stage must be 1 or 2")
    out_dim = config.STAGE1_NUM_CLASSES if stage == 1 else config.STAGE2_NUM_CLASSES
    epochs = config.EPOCHS_STAGE1 if stage == 1 else config.EPOCHS_STAGE2
    Xtr = torch.load(os.path.join(config.DATA_DIR,"X_train.pt"), map_location="cpu", weights_only=True)
    ytr = torch.load(os.path.join(config.DATA_DIR,"y_train.pt"), map_location="cpu", weights_only=True)
    Xv = torch.load(os.path.join(config.DATA_DIR,"X_val.pt"), map_location="cpu", weights_only=True)
    yv = torch.load(os.path.join(config.DATA_DIR,"y_val.pt"), map_location="cpu", weights_only=True)
    if stage == 1:
        ytr, yv = (ytr != 0).long(), (yv != 0).long()
    else:
        mt, mv = ytr != 0, yv != 0
        Xtr, ytr, Xv, yv = Xtr[mt], ytr[mt]-1, Xv[mv], yv[mv]-1
    counts = torch.bincount(ytr, minlength=out_dim).float()
    if (counts == 0).any(): raise RuntimeError(f"Training split lacks a stage-{stage} class: {counts.tolist()}")
    weights = (len(ytr) / (out_dim * counts)).clamp(config.WEIGHT_CLIP_MIN, config.WEIGHT_CLIP_MAX)
    train_dataset = TensorDataset(Xtr, ytr)
    if stage == 2:
        sample_weights = torch.sqrt(1.0 / counts)[ytr].double()
        sampler = WeightedRandomSampler(sample_weights, num_samples=len(ytr), replacement=True)
        train_loader = DataLoader(train_dataset, batch_size=config.BATCH_SIZE, sampler=sampler)
    else:
        train_loader = DataLoader(train_dataset, batch_size=config.BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(TensorDataset(Xv,yv), batch_size=config.BATCH_SIZE, shuffle=False)
    if stage == 2:
        arch = {"proj_features": config.STAGE2_HIDDEN[0], "recurrent_features": config.STAGE2_HIDDEN[1],
                "hidden_features": config.STAGE2_HIDDEN[2], "dropout_p": config.MODEL_DROPOUT}
        lr, decay = min(config.LEARNING_RATE, 3e-4), config.WEIGHT_DECAY
    else:
        arch = {"proj_features": config.STAGE1_HIDDEN[0],
                "recurrent_features": config.STAGE1_HIDDEN[1],
                "hidden_features": config.STAGE1_HIDDEN[2],
                "dropout_p": config.MODEL_DROPOUT}
        lr, decay = config.LEARNING_RATE, config.WEIGHT_DECAY
    model = RecurrentLIFSNN(in_features=config.INPUT_DIM, out_features=out_dim,
                            time_steps=config.TIME_STEPS, **arch).to(DEVICE)
    priors = counts / counts.sum() if stage == 2 else None
    criterion = WeightedFocalLoss(
        weights.to(DEVICE),
        gamma=config.STAGE2_FOCAL_GAMMA if stage == 2 else config.FOCAL_GAMMA,
        class_priors=priors.to(DEVICE) if priors is not None else None,
        logit_adjustment_tau=config.LOGIT_ADJUSTMENT_TAU if stage == 2 else 0.0,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=config.LR_SCHEDULER_FACTOR,
        patience=config.LR_SCHEDULER_PATIENCE)
    history = {"train_loss":[],"val_loss":[],"train_acc":[],"val_acc":[],
               "val_macro_f1":[],"learning_rate":[],"best_epoch":None}
    best_macro_f1 = -1.0
    best_val_loss = float("inf")
    stale_epochs = 0
    os.makedirs(config.CHECKPOINT_DIR, exist_ok=True)
    name = "stage1_binary_snn.pth" if stage == 1 else "stage2_arrhythmia_snn.pth"
    for epoch in range(epochs):
        model.train(); loss_sum=0.; correct=total=0
        for xb,yb in train_loader:
            xb,yb=xb.to(DEVICE),yb.to(DEVICE); optimizer.zero_grad(set_to_none=True)
            if stage == 2:
                # Physiological mixup interpolates complete beats, including
                # causal rhythm descriptors, without consulting validation/test.
                lam = float(np.random.beta(config.STAGE2_MIXUP_ALPHA, config.STAGE2_MIXUP_ALPHA))
                perm = torch.randperm(len(xb), device=DEVICE)
                xb = lam * xb + (1.0 - lam) * xb[perm]
                logits, spike_rate = model(xb)
                loss = lam * criterion(logits, yb) + (1.0 - lam) * criterion(logits, yb[perm])
            else:
                logits, spike_rate = model(xb); loss = criterion(logits, yb)
            if stage == 2:
                loss = loss + config.LAMBDA_SPARSITY * torch.square(spike_rate - config.TARGET_FIRING_RATE)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0); optimizer.step()
            loss_sum += loss.item()*len(yb); correct += (logits.argmax(1)==yb).sum().item(); total += len(yb)
        history["train_loss"].append(loss_sum/max(total,1)); history["train_acc"].append(correct/max(total,1))
        model.eval(); vloss=0.; vc=vt=0; val_targets=[]; val_preds=[]
        with torch.no_grad():
            for xb,yb in val_loader:
                xb,yb=xb.to(DEVICE),yb.to(DEVICE); logits,_=model(xb)
                vloss += criterion(logits,yb).item()*len(yb); vc += (logits.argmax(1)==yb).sum().item(); vt += len(yb)
                val_targets.extend(yb.cpu().tolist()); val_preds.extend(logits.argmax(1).cpu().tolist())
        val_loss=vloss/max(vt,1); macro_f1=f1_score(val_targets,val_preds,labels=list(range(out_dim)),average="macro",zero_division=0)
        history["val_loss"].append(val_loss); history["val_acc"].append(vc/max(vt,1)); history["val_macro_f1"].append(macro_f1)
        scheduler.step(val_loss)
        history["learning_rate"].append(float(optimizer.param_groups[0]["lr"]))
        print(f"Stage {stage} epoch {epoch+1}/{epochs}: loss={history['train_loss'][-1]:.4f}, val_loss={val_loss:.4f}, val_acc={history['val_acc'][-1]:.4f}, val_macro_f1={macro_f1:.4f}")
        if macro_f1 > best_macro_f1 + 1e-4 or (abs(macro_f1-best_macro_f1) <= 1e-4 and val_loss < best_val_loss):
            best_macro_f1=macro_f1; best_val_loss=val_loss; stale_epochs=0
            history["best_epoch"] = epoch + 1
            torch.save({"model_state_dict":model.state_dict(),"stage":stage,"input_dim":config.INPUT_DIM,"out_features":out_dim,"epoch":epoch+1,"best_epoch":epoch+1,"val_loss":val_loss,"val_macro_f1":macro_f1,"architecture":arch,"seed":config.SEED,"class_priors":priors.tolist() if priors is not None else None}, os.path.join(config.CHECKPOINT_DIR,name))
        else:
            stale_epochs += 1
            if stale_epochs >= config.EARLY_STOPPING_PATIENCE:
                print(f"Early stopping after {epoch+1} epochs; best validation macro-F1={best_macro_f1:.4f}")
                break
    os.makedirs(config.OUTPUT_DIR,exist_ok=True)
    hist_path=os.path.join(config.OUTPUT_DIR,"training_history.pt")
    old=torch.load(hist_path,map_location="cpu",weights_only=False) if os.path.exists(hist_path) else {}
    if not isinstance(old,dict): old={}
    old[f"stage{stage}"]=history; torch.save(old,hist_path)
    print(f"Best validation macro-F1={best_macro_f1:.4f}; checkpoint: {os.path.join(config.CHECKPOINT_DIR,name)}")

if __name__ == "__main__":
    import argparse
    parser=argparse.ArgumentParser(); parser.add_argument("stage",type=int,choices=(1,2)); train(parser.parse_args().stage)
