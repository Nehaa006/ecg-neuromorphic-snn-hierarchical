"""Evaluate the hierarchical detector on untouched DS2 and export diagnostics."""
import os, sys, time, json, argparse, csv
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc, f1_score, precision_recall_curve, average_precision_score

ROOT=os.path.abspath(os.path.join(os.path.dirname(__file__),"..")); sys.path.insert(0,ROOT)
import config
from src.models.rmlp_snn import RecurrentLIFSNN

DEVICE=torch.device("cuda" if torch.cuda.is_available() else "cpu")
PLOTS=os.path.join("outputs","plots"); TABLES=os.path.join("outputs","tables")
STAGE1_THRESHOLD=float(os.environ.get("STAGE1_THRESHOLD","0.85"))
STAGE2_CONF_THRESHOLD=float(os.environ.get("STAGE2_CONF_THRESHOLD","0.50"))
NAMES=["N","S","V","F"]

def load_model(path,nout):
    ckpt=torch.load(path,map_location=DEVICE,weights_only=True)
    state=ckpt.get("model_state_dict",ckpt) if isinstance(ckpt,dict) else ckpt
    arch=ckpt.get("architecture",{}) if isinstance(ckpt,dict) else {}
    model=RecurrentLIFSNN(in_features=config.INPUT_DIM,out_features=nout,time_steps=config.TIME_STEPS,**arch).to(DEVICE)
    model.load_state_dict(state); model.eval(); return model

def calibrate_thresholds(s1, s2):
    """Choose routing thresholds from DS1 validation only; DS2 stays untouched."""
    xv=torch.load(os.path.join(config.DATA_DIR,"X_val.pt"),map_location="cpu",weights_only=True)
    yv=torch.load(os.path.join(config.DATA_DIR,"y_val.pt"),map_location="cpu",weights_only=True).numpy()
    p1_parts=[]; p2_parts=[]
    with torch.no_grad():
        for start in range(0,len(xv),128):
            xb=xv[start:start+128].to(DEVICE)
            o1=s1(xb); o1=o1[0] if isinstance(o1,tuple) else o1
            o2=s2(xb); o2=o2[0] if isinstance(o2,tuple) else o2
            p1_parts.append(F.softmax(o1,dim=1)[:,1].cpu().numpy())
            p2_parts.append(F.softmax(o2,dim=1).cpu().numpy())
    p1=np.concatenate(p1_parts); p2=np.concatenate(p2_parts)
    best=(-1.0,None,None)
    for t in np.round(np.arange(0.02,0.901,0.01),2):
        route=p1>=t
        for conf_t in (0.2,0.3,0.4,0.5,0.6,0.7,0.8):
            pred=np.zeros(len(yv),dtype=np.int64); conf=p2.max(axis=1); cls=p2.argmax(axis=1)
            accepted=route & (conf>=conf_t); pred[accepted]=cls[accepted]+1
            score=f1_score(yv,pred,labels=[0,1,2,3],average="macro",zero_division=0)
            if score>best[0]: best=(score,float(t),float(conf_t))
    result={"stage1_threshold":best[1],"stage2_conf_threshold":best[2],
            "ds1_validation_macro_f1":best[0],"selection":"grid search on DS1 validation macro-F1",
            "used_ds2_for_selection":False}
    os.makedirs(TABLES,exist_ok=True)
    with open(os.path.join(TABLES,"thresholds_validation.json"),"w",encoding="utf-8") as f: json.dump(result,f,indent=2)
    print(f"DS1 validation selected thresholds: Stage 1={best[1]:.2f}, Stage 2 confidence={best[2]:.2f}, macro-F1={best[0]:.4f}")
    return best[1],best[2]

def evaluate(threshold1=STAGE1_THRESHOLD, threshold2=STAGE2_CONF_THRESHOLD, calibrate=False):
    os.makedirs(PLOTS,exist_ok=True); os.makedirs(TABLES,exist_ok=True)
    X=torch.load(os.path.join(config.DATA_DIR,"X_test.pt"),map_location="cpu",weights_only=True)
    y=torch.load(os.path.join(config.DATA_DIR,"y_test.pt"),map_location="cpu",weights_only=True).numpy()
    s1=load_model(os.path.join(config.CHECKPOINT_DIR,"stage1_binary_snn.pth"),2)
    s2=load_model(os.path.join(config.CHECKPOINT_DIR,"stage2_arrhythmia_snn.pth"),3)
    margins=None
    selected=os.path.join(TABLES,"thresholds_validation.json")
    if not calibrate and os.path.exists(selected):
        with open(selected,encoding="utf-8") as f: saved=json.load(f)
        threshold1=float(saved.get("stage1_threshold",threshold1))
        threshold2=float(saved.get("stage2_conf_threshold",threshold2))
        margins=saved.get("stage2_class_margins")
    if calibrate: threshold1,threshold2=calibrate_thresholds(s1,s2)
    pred=np.zeros(len(y),dtype=np.int64); probs=np.zeros((len(y),4),dtype=np.float64); latency=[]
    with torch.no_grad():
        for start in range(0,len(X),128):
            xb=X[start:start+128].to(DEVICE); t0=time.perf_counter()
            o1=s1(xb); o1=o1[0] if isinstance(o1,tuple) else o1
            p1=F.softmax(o1,dim=1)
            route=p1[:,1]>=threshold1
            batch_probs=torch.zeros((len(xb),4),device=DEVICE); batch_probs[:,0]=p1[:,0]
            if route.any():
                o2=s2(xb[route]); o2=o2[0] if isinstance(o2,tuple) else o2
                p2=F.softmax(o2,dim=1); batch_probs[route,1:]=p1[route,1:2]*p2
                global_idx=torch.where(route)[0]
                if margins:
                    tau=torch.tensor([margins[k] for k in ("S","V","F")],device=DEVICE,dtype=p2.dtype)
                    ratio=p2/tau; conf,cls=ratio.max(dim=1); accepted=conf>=1.0
                else:
                    conf,cls=p2.max(dim=1); accepted=conf>=threshold2
                pred[start+global_idx[accepted].cpu().numpy()]=cls[accepted].cpu().numpy()+1
            probs[start:start+len(xb)]=batch_probs.cpu().numpy()
            latency.extend([((time.perf_counter()-t0)/len(xb))*1e6]*len(xb))
    np.save(os.path.join(PLOTS,"latency_us.npy"),np.asarray(latency,dtype=np.float32))
    report=classification_report(y,pred,labels=[0,1,2,3],target_names=NAMES,output_dict=True,zero_division=0,digits=4)
    cm=confusion_matrix(y,pred,labels=[0,1,2,3]); cmn=confusion_matrix(y,pred,labels=[0,1,2,3],normalize="true")
    np.savetxt(os.path.join(TABLES,"ds2_confusion_matrix_raw.csv"),cm,fmt="%d",delimiter=",",header=",".join(NAMES),comments="")
    np.savetxt(os.path.join(TABLES,"ds2_confusion_matrix_normalized.csv"),cmn,fmt="%.6f",delimiter=",",header=",".join(NAMES),comments="")
    for matrix,fmt,file,title in ((cm,"d","confusion_matrix.png","DS2 confusion matrix"),(cmn,".2f","confusion_matrix_normalized.png","DS2 row-normalized confusion matrix")):
        plt.figure(figsize=(7,6)); sns.heatmap(matrix,annot=True,fmt=fmt,cmap="Blues",xticklabels=NAMES,yticklabels=NAMES); plt.xlabel("Predicted"); plt.ylabel("True"); plt.title(title); plt.tight_layout(); plt.savefig(os.path.join(PLOTS,file)); plt.close()
    # Continuous unconditional hierarchical probabilities (N mass + routed S/V/F mass).
    plt.figure(figsize=(8,6)); yhot=np.eye(4)[y]
    for i,n in enumerate(NAMES):
        if len(np.unique(yhot[:,i]))<2: continue
        fpr,tpr,_=roc_curve(yhot[:,i],probs[:,i]); plt.plot(fpr,tpr,label=f"{n} AUC={auc(fpr,tpr):.3f}")
    plt.plot([0,1],[0,1],"k--"); plt.xlabel("False positive rate"); plt.ylabel("True positive rate"); plt.title("DS2 one-vs-rest ROC"); plt.legend(); plt.grid(alpha=.3); plt.tight_layout(); plt.savefig(os.path.join(PLOTS,"roc_auc_curves.png")); plt.close()
    plt.figure(figsize=(8,6))
    for i,n in enumerate(NAMES):
        if len(np.unique(yhot[:,i]))<2: continue
        precision,recall,_=precision_recall_curve(yhot[:,i],probs[:,i]); ap=average_precision_score(yhot[:,i],probs[:,i])
        plt.plot(recall,precision,label=f"{n} AP={ap:.3f}")
    plt.xlabel("Recall");plt.ylabel("Precision");plt.title("DS2 one-vs-rest precision–recall");plt.legend();plt.grid(alpha=.3);plt.tight_layout();plt.savefig(os.path.join(PLOTS,"precision_recall_curves.png"));plt.close()
    vals=[report[n]["f1-score"] for n in NAMES]; angles=np.linspace(0,2*np.pi,4,endpoint=False); vals+=vals[:1]; angles=np.r_[angles,angles[:1]]
    fig,ax=plt.subplots(figsize=(6,6),subplot_kw={"polar":True}); ax.plot(angles,vals); ax.fill(angles,vals,alpha=.2); ax.set_xticks(angles[:-1],NAMES); ax.set_ylim(0,1); ax.set_title("DS2 per-class F1"); fig.tight_layout(); fig.savefig(os.path.join(PLOTS,"radar_metrics.png")); plt.close(fig)
    plot_training_history()
    plt.figure(figsize=(8,5))
    for path,label in ((os.path.join(config.CHECKPOINT_DIR,"stage1_binary_snn.pth"),"Stage 1"),(os.path.join(config.CHECKPOINT_DIR,"stage2_arrhythmia_snn.pth"),"Stage 2")):
        model=load_model(path,2 if label=="Stage 1" else 3); weights=np.concatenate([p.detach().cpu().numpy().ravel() for p in model.parameters()]); plt.hist(weights,bins=60,density=True,alpha=.5,label=label)
    plt.legend(); plt.xlabel("Weight"); plt.ylabel("Density"); plt.title("Model weight distributions"); plt.tight_layout(); plt.savefig(os.path.join(PLOTS,"weight_distribution.png")); plt.close()
    sample=X[0].numpy(); plt.figure(figsize=(10,5)); plt.subplot(2,1,1); plt.plot(sample[:, :192].T,alpha=.5); plt.title("Encoded 192-point morphology"); plt.subplot(2,1,2); on=np.argwhere(sample[:,:192]>0); off=np.argwhere(sample[:,:192]<0); plt.scatter(on[:,1],on[:,0],s=3,c="red",label="ON"); plt.scatter(off[:,1],off[:,0],s=3,c="blue",label="OFF"); plt.xlabel("Morphology sample"); plt.ylabel("Time step"); plt.legend(); plt.tight_layout(); plt.savefig(os.path.join(PLOTS,"raster_plot.png")); plt.close()
    flat=X.reshape(-1,config.INPUT_DIM); rng=np.random.default_rng(42); flat=flat[rng.choice(len(flat),min(len(flat),10000),replace=False)]; corr=np.corrcoef(flat,rowvar=False); plt.figure(figsize=(12,10)); sns.heatmap(corr,cmap="coolwarm",center=0,vmin=-1,vmax=1,cbar_kws={"shrink":.7}); plt.title("Feature correlation matrix"); plt.tight_layout(); plt.savefig(os.path.join(PLOTS,"multicollinearity_matrix.png")); plt.close()
    with open(os.path.join(TABLES,"ds2_final_metrics.tex"),"w",encoding="utf-8") as f:
        route_desc=(f"Stage 1 threshold {threshold1:.2f}; Stage 2 class margins S={margins['S']:.2f}, V={margins['V']:.2f}, F={margins['F']:.2f}" if margins else f"Stage 1 threshold {threshold1:.2f}, Stage 2 confidence {threshold2:.2f}")
        f.write(f"\\begin{{table}}[h]\n\\centering\n\\caption{{DS2 hierarchical AAMI metrics ({route_desc})}}\n\\begin{{tabular}}{{lrrrr}}\n\\hline\nClass & Precision & Recall & F1 & Support \\\\\n\\hline\n")
        for n in NAMES: f.write(f"{n} & {report[n]['precision']:.4f} & {report[n]['recall']:.4f} & {report[n]['f1-score']:.4f} & {int(report[n]['support'])} \\\\\n")
        f.write(f"\\hline\nAccuracy & \\multicolumn{{4}}{{c}}{{{report['accuracy']:.4f}}} \\\\\n\\hline\n\\end{{tabular}}\n\\end{{table}}\n")
    fields=("class","precision","recall","f1","support")
    with open(os.path.join(TABLES,"ds2_final_metrics.csv"),"w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for n in NAMES:w.writerow({"class":n,"precision":report[n]["precision"],"recall":report[n]["recall"],"f1":report[n]["f1-score"],"support":int(report[n]["support"])})
        for key in ("macro avg","weighted avg"):w.writerow({"class":key,"precision":report[key]["precision"],"recall":report[key]["recall"],"f1":report[key]["f1-score"],"support":int(report[key]["support"])})
    print(classification_report(y,pred,labels=[0,1,2,3],target_names=NAMES,zero_division=0,digits=4))
    print(f"Evaluation thresholds: Stage 1={threshold1:.2f}, Stage 2 confidence={threshold2:.2f}")
    print(f"Saved diagnostics to {PLOTS} and {TABLES}; mean latency={np.mean(latency):.2f} us/sample")

def plot_training_history():
    path=os.path.join("outputs","training_history.pt")
    if not os.path.exists(path): return
    h=torch.load(path,map_location="cpu",weights_only=False)
    stages={k:v for k,v in h.items() if k.startswith("stage") and isinstance(v,dict)} if isinstance(h,dict) else {}
    required=("train_loss","val_loss")
    if not stages and isinstance(h,dict) and all(k in h for k in required): stages={"model":h}
    if not stages: print("No recognized history entries; skipping training_curves.png"); return
    fig,axes=plt.subplots(2,1,figsize=(10,8))
    has_acc=False;has_macro=False
    for name,v in stages.items():
        if not all(k in v for k in required): continue
        axes[0].plot(v["train_loss"],label=f"{name} train"); axes[0].plot(v["val_loss"],"--",label=f"{name} val")
        if "train_acc" in v and "val_acc" in v:
            axes[1].plot(v["train_acc"],label=f"{name} train acc"); axes[1].plot(v["val_acc"],"--",label=f"{name} val acc");has_acc=True
        if "val_macro_f1" in v:
            axes[1].plot(v["val_macro_f1"],":",label=f"{name} val macro-F1");has_macro=True
    axes[0].set_title("Loss"); axes[1].set_title("Accuracy / validation macro-F1" if has_macro else "Accuracy"); [ax.legend() for ax in axes]; [ax.grid(alpha=.3) for ax in axes]; fig.tight_layout(); fig.savefig(os.path.join(PLOTS,"training_curves.png")); plt.close(fig)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--calibrate-thresholds",action="store_true",help="select routing thresholds using DS1 validation only")
    args=parser.parse_args()
    evaluate(calibrate=args.calibrate_thresholds)
