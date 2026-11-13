"""Shared focal-loss trainer for the two hierarchy stages."""
import os, sys
import torch
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import f1_score

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path: sys.path.insert(0, ROOT)
import config
from src.models.rmlp_snn import RecurrentLIFSNN
from src.training.loss import WeightedFocalLoss

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def train(stage):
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
    train_loader = DataLoader(TensorDataset(Xtr,ytr), batch_size=config.BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(TensorDataset(Xv,yv), batch_size=config.BATCH_SIZE, shuffle=False)
    if stage == 2:
        arch = {"proj_features": 32, "recurrent_features": 32,
                "hidden_features": 16, "dropout_p": 0.7}
        lr, decay = min(config.LEARNING_RATE, 3e-4), 2e-2
    else:
        arch = {"proj_features": config.NEURONS_IN_PROJ,
                "recurrent_features": config.NEURONS_RECURRENT,
                "hidden_features": config.NEURONS_HIDDEN,
                "dropout_p": config.MODEL_DROPOUT}
        lr, decay = config.LEARNING_RATE, max(config.WEIGHT_DECAY, 1e-3)
    model = RecurrentLIFSNN(in_features=config.INPUT_DIM, out_features=out_dim,
                            time_steps=config.TIME_STEPS, **arch).to(DEVICE)
    criterion = WeightedFocalLoss(weights.to(DEVICE), gamma=config.FOCAL_GAMMA)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=decay)
    history = {"train_loss":[],"val_loss":[],"train_acc":[],"val_acc":[]}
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
                # Mild morphology jitter reduces memorization of the few rare
                # arrhythmia beats while leaving RR features structurally intact.
                scale = torch.empty((len(xb),1,1),device=DEVICE).uniform_(0.95,1.05)
                xb = xb.clone(); xb[:,:,:192] = xb[:,:,:192] * scale
                xb = xb + torch.randn_like(xb) * 0.03
            logits=model(xb)[0]; loss=criterion(logits,yb); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0); optimizer.step()
            loss_sum += loss.item()*len(yb); correct += (logits.argmax(1)==yb).sum().item(); total += len(yb)
        history["train_loss"].append(loss_sum/max(total,1)); history["train_acc"].append(correct/max(total,1))
        model.eval(); vloss=0.; vc=vt=0; val_targets=[]; val_preds=[]
        with torch.no_grad():
            for xb,yb in val_loader:
                xb,yb=xb.to(DEVICE),yb.to(DEVICE); logits=model(xb)[0]
                vloss += criterion(logits,yb).item()*len(yb); vc += (logits.argmax(1)==yb).sum().item(); vt += len(yb)
                val_targets.extend(yb.cpu().tolist()); val_preds.extend(logits.argmax(1).cpu().tolist())
        val_loss=vloss/max(vt,1); macro_f1=f1_score(val_targets,val_preds,labels=list(range(out_dim)),average="macro",zero_division=0)
        history["val_loss"].append(val_loss); history["val_acc"].append(vc/max(vt,1)); history.setdefault("val_macro_f1",[]).append(macro_f1)
        print(f"Stage {stage} epoch {epoch+1}/{epochs}: loss={history['train_loss'][-1]:.4f}, val_loss={val_loss:.4f}, val_acc={history['val_acc'][-1]:.4f}, val_macro_f1={macro_f1:.4f}")
        if macro_f1 > best_macro_f1 + 1e-4 or (abs(macro_f1-best_macro_f1) <= 1e-4 and val_loss < best_val_loss):
            best_macro_f1=macro_f1; best_val_loss=val_loss; stale_epochs=0
            torch.save({"model_state_dict":model.state_dict(),"stage":stage,"input_dim":config.INPUT_DIM,"out_features":out_dim,"epoch":epoch+1,"val_loss":val_loss,"val_macro_f1":macro_f1,"architecture":arch}, os.path.join(config.CHECKPOINT_DIR,name))
        else:
            stale_epochs += 1
            patience = 3 if stage == 2 else config.EARLY_STOPPING_PATIENCE
            if stale_epochs >= patience:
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
