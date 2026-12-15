"""Train one-vs-rest SNN specialists for S, V, and F on DS1 arrhythmia beats."""
import os,sys
import torch
from torch.utils.data import DataLoader,TensorDataset
from sklearn.metrics import f1_score

ROOT=os.path.abspath(os.path.join(os.path.dirname(__file__),".."));sys.path.insert(0,ROOT)
import config
from src.models.rmlp_snn import RecurrentLIFSNN
from src.training.loss import WeightedFocalLoss

def main():
    torch.manual_seed(42);device=torch.device("cpu")
    path=config.DATA_DIR
    X=torch.load(os.path.join(path,"X_train.pt"),weights_only=True);y=torch.load(os.path.join(path,"y_train.pt"),weights_only=True)
    Xv=torch.load(os.path.join(path,"X_val.pt"),weights_only=True);yv=torch.load(os.path.join(path,"y_val.pt"),weights_only=True)
    mt=y>0;mv=yv>0;X,y=X[mt],y[mt];Xv,yv=Xv[mv],yv[mv]-1;y=y-1
    os.makedirs(config.CHECKPOINT_DIR,exist_ok=True)
    histories={}
    for target,name in enumerate(("S","V","F")):
        yt=(y==target).long();yvt=(yv==target).long();counts=torch.bincount(yt,minlength=2).float()
        weights=(len(yt)/(2*counts)).clamp(config.WEIGHT_CLIP_MIN,config.WEIGHT_CLIP_MAX)
        tr=DataLoader(TensorDataset(X,yt),batch_size=config.BATCH_SIZE,shuffle=True)
        va=DataLoader(TensorDataset(Xv,yvt),batch_size=256,shuffle=False)
        arch={"proj_features":32,"recurrent_features":32,"hidden_features":16,"dropout_p":0.55}
        model=RecurrentLIFSNN(in_features=config.INPUT_DIM,out_features=2,time_steps=config.TIME_STEPS,**arch)
        loss_fn=WeightedFocalLoss(weights,gamma=config.FOCAL_GAMMA);opt=torch.optim.AdamW(model.parameters(),lr=4e-4,weight_decay=.02)
        hist={"train_loss":[],"val_loss":[],"train_macro_f1":[],"val_macro_f1":[]};best=-1.;bestloss=float("inf");stale=0
        out=os.path.join(config.CHECKPOINT_DIR,f"stage2_ovr_{name}.pth")
        for epoch in range(25):
            model.train();ls=0.;yt_all=[];pt_all=[]
            for xb,yb in tr:
                scale=torch.empty((len(xb),1,1)).uniform_(.97,1.03);xb=xb.clone();xb[:,:,:192]*=scale;xb+=torch.randn_like(xb)*.02
                opt.zero_grad(set_to_none=True);z=model(xb)[0];loss=loss_fn(z,yb);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.);opt.step()
                ls+=loss.item()*len(yb);yt_all.extend(yb.tolist());pt_all.extend(z.argmax(1).detach().tolist())
            hist["train_loss"].append(ls/len(yt));hist["train_macro_f1"].append(f1_score(yt_all,pt_all,labels=[0,1],average="macro",zero_division=0))
            model.eval();vl=0.;yv_all=[];pv_all=[]
            with torch.no_grad():
                for xb,yb in va:
                    z=model(xb)[0];vl+=loss_fn(z,yb).item()*len(yb);yv_all.extend(yb.tolist());pv_all.extend(z.argmax(1).tolist())
            vloss=vl/len(yvt);macro=f1_score(yv_all,pv_all,labels=[0,1],average="macro",zero_division=0)
            hist["val_loss"].append(vloss);hist["val_macro_f1"].append(macro)
            print(f"OVR {name} epoch {epoch+1}: train_loss={hist['train_loss'][-1]:.4f} val_loss={vloss:.4f} val_macro_f1={macro:.4f}")
            if macro>best+1e-4 or (abs(macro-best)<=1e-4 and vloss<bestloss):
                best=macro;bestloss=vloss;stale=0;torch.save({"model_state_dict":model.state_dict(),"architecture":arch,"input_dim":config.INPUT_DIM,"out_features":2,"target":name,"epoch":epoch+1,"val_macro_f1":macro},out)
            else:
                stale+=1
                if stale>=5:print(f"OVR {name} early stop; best val macro-F1={best:.4f}");break
        histories[name]=hist
    hp=os.path.join(config.OUTPUT_DIR,"training_history.pt");old=torch.load(hp,map_location="cpu",weights_only=False) if os.path.exists(hp) else {};old["stage2_ovr"]=histories;torch.save(old,hp)

if __name__=="__main__":main()
