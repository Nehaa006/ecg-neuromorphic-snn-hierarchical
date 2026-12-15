"""Train a Stage-2 challenger with softer class balancing and regularization."""
import os,sys,json
import numpy as np
import torch
from torch.utils.data import DataLoader,TensorDataset,WeightedRandomSampler
from sklearn.metrics import f1_score
ROOT=os.path.abspath(os.path.join(os.path.dirname(__file__),".."));sys.path.insert(0,ROOT);os.chdir(ROOT)
import config
from src.models.rmlp_snn import RecurrentLIFSNN
from src.training.loss import WeightedFocalLoss

def main():
    torch.manual_seed(143);np.random.seed(143)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    X=torch.load(os.path.join(config.DATA_DIR,"X_train.pt"),weights_only=True)
    y=torch.load(os.path.join(config.DATA_DIR,"y_train.pt"),weights_only=True)
    Xv=torch.load(os.path.join(config.DATA_DIR,"X_val.pt"),weights_only=True)
    yv=torch.load(os.path.join(config.DATA_DIR,"y_val.pt"),weights_only=True)
    mt=y>0;mv=yv>0;X,y=X[mt],y[mt]-1;Xv,yv=Xv[mv],yv[mv]-1
    counts=torch.bincount(y,minlength=3).float()
    # Square-root inverse frequency is deliberately softer than full inverse weighting.
    cls_w=(counts.sum()/counts).sqrt(); cls_w=cls_w/cls_w.mean()
    sample_w=cls_w[y]
    sampler=WeightedRandomSampler(sample_w.double(),num_samples=len(y),replacement=True)
    loader=DataLoader(TensorDataset(X,y),batch_size=64,sampler=sampler)
    val=DataLoader(TensorDataset(Xv,yv),batch_size=256,shuffle=False)
    arch={"proj_features":48,"recurrent_features":48,"hidden_features":24,"dropout_p":0.4}
    model=RecurrentLIFSNN(in_features=config.INPUT_DIM,out_features=3,time_steps=config.TIME_STEPS,**arch).to(device)
    lossfn=WeightedFocalLoss(torch.ones(3,device=device),gamma=1.5)
    opt=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=5e-3)
    best=-1.;bestloss=float("inf");stale=0;hist={"train_loss":[],"val_loss":[],"val_macro_f1":[]}
    ckpt=os.path.join(config.CHECKPOINT_DIR,"stage2_arrhythmia_snn.pth");os.makedirs(config.CHECKPOINT_DIR,exist_ok=True)
    for ep in range(30):
        model.train();ls=0;nt=0
        for xb,yb in loader:
            xb,yb=xb.to(device),yb.to(device)
            # Small morphology-only gain/jitter; leave the RR timing features intact.
            gain=torch.empty((len(xb),1,1),device=device).uniform_(.96,1.04)
            xb=xb.clone();xb[:,:,:192]=xb[:,:,:192]*gain+torch.randn_like(xb[:,:,:192])*.008
            opt.zero_grad(set_to_none=True);logits=model(xb)[0];loss=lossfn(logits,yb);loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),3.);opt.step();ls+=loss.item()*len(yb);nt+=len(yb)
        model.eval();vl=0;targets=[];preds=[]
        with torch.no_grad():
            for xb,yb in val:
                logits=model(xb.to(device))[0];vl+=lossfn(logits,yb.to(device)).item()*len(yb)
                targets.extend(yb.tolist());preds.extend(logits.argmax(1).cpu().tolist())
        vl/=len(yv);mf=f1_score(targets,preds,labels=[0,1,2],average="macro",zero_division=0)
        hist["train_loss"].append(ls/nt);hist["val_loss"].append(vl);hist["val_macro_f1"].append(float(mf))
        print(f"epoch {ep+1:02d}: train_loss={ls/nt:.4f} val_loss={vl:.4f} arrhythmia_macro_f1={mf:.4f}",flush=True)
        if mf>best+1e-4 or (abs(mf-best)<=1e-4 and vl<bestloss):
            best,bestloss,stale=mf,vl,0
            torch.save({"model_state_dict":model.state_dict(),"stage":2,"input_dim":config.INPUT_DIM,"out_features":3,"epoch":ep+1,"val_loss":vl,"val_macro_f1":mf,"architecture":arch,"method":"sqrt-inverse weighted sampler, focal gamma 1.5, morphology jitter"},ckpt)
        else:
            stale+=1
            if stale>=5: print("early stopping",flush=True);break
    torch.save(hist,"outputs/stage2_balanced_history.pt")
    hp="outputs/training_history.pt"
    combined=torch.load(hp,map_location="cpu",weights_only=False) if os.path.exists(hp) else {}
    if not isinstance(combined,dict): combined={}
    combined.pop("stage2",None)  # remove the superseded Stage-2 run from the plotted history
    combined["stage2_balanced"]=hist
    torch.save(combined,hp)
    print("best conditional DS1 validation macro-F1",best,"checkpoint",ckpt)
if __name__=="__main__":main()
