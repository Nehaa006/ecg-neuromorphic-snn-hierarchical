"""Train a direct four-class SNN as a gate-free challenger to the cascade."""
import os,sys
import torch
from torch.utils.data import DataLoader,TensorDataset
from sklearn.metrics import f1_score

ROOT=os.path.abspath(os.path.join(os.path.dirname(__file__),".."));sys.path.insert(0,ROOT)
import config
from src.models.rmlp_snn import RecurrentLIFSNN
from src.training.loss import WeightedFocalLoss

def main():
    torch.manual_seed(42)
    X=torch.load(os.path.join(config.DATA_DIR,"X_train.pt"),map_location="cpu",weights_only=True)
    y=torch.load(os.path.join(config.DATA_DIR,"y_train.pt"),map_location="cpu",weights_only=True)
    Xv=torch.load(os.path.join(config.DATA_DIR,"X_val.pt"),map_location="cpu",weights_only=True)
    yv=torch.load(os.path.join(config.DATA_DIR,"y_val.pt"),map_location="cpu",weights_only=True)
    counts=torch.bincount(y,minlength=4).float();weights=(len(y)/(4*counts)).clamp(config.WEIGHT_CLIP_MIN,config.WEIGHT_CLIP_MAX)
    print("Direct model class counts:",counts.tolist(),"clipped focal weights:",weights.tolist())
    tr=DataLoader(TensorDataset(X,y),batch_size=config.BATCH_SIZE,shuffle=True)
    va=DataLoader(TensorDataset(Xv,yv),batch_size=256,shuffle=False)
    arch={"proj_features":32,"recurrent_features":32,"hidden_features":16,"dropout_p":0.55}
    model=RecurrentLIFSNN(in_features=config.INPUT_DIM,out_features=4,time_steps=config.TIME_STEPS,**arch)
    loss_fn=WeightedFocalLoss(weights,gamma=config.FOCAL_GAMMA)
    opt=torch.optim.AdamW(model.parameters(),lr=4e-4,weight_decay=0.02)
    hist={"train_loss":[],"val_loss":[],"train_acc":[],"val_acc":[],"val_macro_f1":[]}
    best=-1.;best_loss=float("inf");stale=0;path=os.path.join(config.CHECKPOINT_DIR,"direct_4class_snn.pth");os.makedirs(config.CHECKPOINT_DIR,exist_ok=True)
    for epoch in range(30):
        model.train();ls=0.;targets=[];preds=[]
        for xb,yb in tr:
            scale=torch.empty((len(xb),1,1)).uniform_(.97,1.03);xb=xb.clone();xb[:,:,:192]*=scale;xb+=torch.randn_like(xb)*.02
            opt.zero_grad(set_to_none=True);logits=model(xb)[0];loss=loss_fn(logits,yb);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.);opt.step()
            ls+=loss.item()*len(yb);targets.extend(yb.tolist());preds.extend(logits.argmax(1).detach().tolist())
        hist["train_loss"].append(ls/len(y));hist["train_acc"].append(sum(a==b for a,b in zip(targets,preds))/len(y))
        model.eval();vl=0.;vt=[];vp=[]
        with torch.no_grad():
            for xb,yb in va:
                z=model(xb)[0];vl+=loss_fn(z,yb).item()*len(yb);vt.extend(yb.tolist());vp.extend(z.argmax(1).tolist())
        vloss=vl/len(yv);macro=f1_score(vt,vp,labels=[0,1,2,3],average="macro",zero_division=0)
        hist["val_loss"].append(vloss);hist["val_acc"].append(sum(a==b for a,b in zip(vt,vp))/len(yv));hist["val_macro_f1"].append(macro)
        print(f"Direct epoch {epoch+1}/30: train_loss={hist['train_loss'][-1]:.4f} val_loss={vloss:.4f} val_macro_f1={macro:.4f}")
        if macro>best+1e-4 or (abs(macro-best)<=1e-4 and vloss<best_loss):
            best=macro;best_loss=vloss;stale=0
            torch.save({"model_state_dict":model.state_dict(),"architecture":arch,"input_dim":config.INPUT_DIM,"out_features":4,"epoch":epoch+1,"val_macro_f1":macro,"val_loss":vloss},path)
        else:
            stale+=1
            if stale>=5: print(f"Early stop; best DS1 validation macro-F1={best:.4f}");break
    hp=os.path.join(config.OUTPUT_DIR,"training_history.pt");old=torch.load(hp,map_location="cpu",weights_only=False) if os.path.exists(hp) else {}
    old["direct_4class"]=hist;torch.save(old,hp)
    print(f"Saved direct challenger checkpoint {path}; best validation macro-F1={best:.4f}")

if __name__=="__main__":main()
