"""Export separate DS1 validation, DS2 test, and pooled held-out metrics."""
import os,sys,json,csv
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report,confusion_matrix,accuracy_score,f1_score

ROOT=os.path.abspath(os.path.join(os.path.dirname(__file__),".."));sys.path.insert(0,ROOT)
import config
from scripts.evaluate_and_plot import load_model,NAMES
from scripts.split_dataset import VAL_RECORDS,DS1,DS2

def predict(X,s1,s2,t1,t2,margins=None):
    pred=np.zeros(len(X),dtype=np.int64)
    with torch.no_grad():
        for start in range(0,len(X),256):
            xb=X[start:start+256]
            a=s1(xb);a=a[0] if isinstance(a,tuple) else a;p1=F.softmax(a,1);route=p1[:,1]>=t1
            if route.any():
                b=s2(xb[route]);b=b[0] if isinstance(b,tuple) else b;p2=F.softmax(b,1)
                if margins:
                    tau=torch.tensor([margins[k] for k in ("S","V","F")],dtype=p2.dtype)
                    conf,cls=(p2/tau).max(1);ok=conf>=1.0
                else:
                    conf,cls=p2.max(1);ok=conf>=t2
                idx=torch.where(route)[0][ok];pred[start+idx.numpy()]=cls[ok].numpy()+1
    return pred

def pack(y,pred):
    r=classification_report(y,pred,labels=[0,1,2,3],target_names=NAMES,output_dict=True,zero_division=0)
    return {"accuracy":float(accuracy_score(y,pred)),"macro_f1":float(f1_score(y,pred,labels=[0,1,2,3],average="macro",zero_division=0)),
            "weighted_f1":float(f1_score(y,pred,labels=[0,1,2,3],average="weighted",zero_division=0)),
            "macro_recall":float(r["macro avg"]["recall"]),"support":int(len(y)),
            "classes":{n:{"precision":float(r[n]["precision"]),"recall":float(r[n]["recall"]),"f1":float(r[n]["f1-score"]),"support":int(r[n]["support"])} for n in NAMES},
            "confusion":confusion_matrix(y,pred,labels=[0,1,2,3]).tolist()}

def main():
    os.makedirs(os.path.join("outputs","tables"),exist_ok=True);os.makedirs(os.path.join("outputs","plots"),exist_ok=True)
    with open(os.path.join("outputs","tables","thresholds_validation.json"),encoding="utf-8") as f: th=json.load(f)
    t1,t2=th["stage1_threshold"],th["stage2_conf_threshold"];margins=th.get("stage2_class_margins")
    s1=load_model(os.path.join(config.CHECKPOINT_DIR,"stage1_binary_snn.pth"),2)
    s2=load_model(os.path.join(config.CHECKPOINT_DIR,"stage2_arrhythmia_snn.pth"),3)
    results={}; yparts=[];pparts=[]
    for name in ("val","test"):
        X=torch.load(os.path.join(config.DATA_DIR,f"X_{name}.pt"),map_location="cpu",weights_only=True)
        y=torch.load(os.path.join(config.DATA_DIR,f"y_{name}.pt"),map_location="cpu",weights_only=True).numpy()
        pred=predict(X,s1,s2,t1,t2,margins);results["DS1_validation" if name=="val" else "DS2_test"]=pack(y,pred)
        yparts.append(y);pparts.append(pred)
    results["pooled_heldout_validation_plus_test"]=pack(np.concatenate(yparts),np.concatenate(pparts))
    results["metadata"]={"thresholds":{"stage1":t1,"stage2_confidence":t2,"stage2_class_margins":margins},"DS1_records":list(DS1),"DS1_validation_records":list(VAL_RECORDS),"DS2_records":list(DS2),"DS1_training_metrics_included":False,"warning":"Pooled held-out metrics combine validation and test sets; report DS2_test as the independent benchmark result."}
    with open(os.path.join("outputs","tables","split_performance_metrics.json"),"w",encoding="utf-8") as f:json.dump(results,f,indent=2)
    fields=("split","class","precision","recall","f1","support","accuracy","macro_f1","weighted_f1","macro_recall")
    with open(os.path.join("outputs","tables","split_performance_metrics.csv"),"w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for split in ("DS1_validation","DS2_test","pooled_heldout_validation_plus_test"):
            r=results[split]
            for cl,v in r["classes"].items():w.writerow({"split":split,"class":cl,"precision":v["precision"],"recall":v["recall"],"f1":v["f1"],"support":v["support"],"accuracy":r["accuracy"],"macro_f1":r["macro_f1"],"weighted_f1":r["weighted_f1"],"macro_recall":r["macro_recall"]})
    with open(os.path.join("outputs","tables","split_performance_metrics.tex"),"w",encoding="utf-8") as f:
        f.write("\\begin{table}[t]\n\\centering\n\\caption{Hierarchical SNN metrics by held-out split}\n\\begin{tabular}{llrrrr}\n\\hline\nSplit & Class & Precision & Recall & F1 & Support \\\\\n\\hline\n")
        for split in ("DS1_validation","DS2_test"):
            for cl,v in results[split]["classes"].items():f.write(f"{split.replace('_',' ')} & {cl} & {v['precision']:.4f} & {v['recall']:.4f} & {v['f1']:.4f} & {v['support']} \\\\\n")
        f.write("\\hline\n\\end{tabular}\n\\end{table}\n")
    fig,axes=plt.subplots(1,2,figsize=(12,5))
    for ax,split,title in ((axes[0],"DS1_validation","DS1 validation"),(axes[1],"DS2_test","DS2 independent test")):
        cm=np.asarray(results[split]["confusion"]);norm=cm/np.maximum(cm.sum(axis=1,keepdims=True),1)
        sns.heatmap(norm,annot=True,fmt=".2f",vmin=0,vmax=1,cmap="Blues",xticklabels=NAMES,yticklabels=NAMES,ax=ax,cbar=ax is axes[1]);ax.set_title(title);ax.set_xlabel("Predicted");ax.set_ylabel("True")
    route_text=(f"gate {t1:.2f}; margins {margins}" if margins else f"thresholds {t1:.2f}/{t2:.2f}")
    fig.suptitle(f"Hierarchical SNN held-out confusion matrices ({route_text})");fig.tight_layout();fig.savefig(os.path.join("outputs","plots","split_confusion_matrices.png"),dpi=160);plt.close(fig)
    labels=NAMES+ ["Macro F1","Weighted F1"];x=np.arange(len(labels));w=.36
    vals1=[results["DS1_validation"]["classes"][n]["f1"] for n in NAMES]+[results["DS1_validation"]["macro_f1"],results["DS1_validation"]["weighted_f1"]]
    vals2=[results["DS2_test"]["classes"][n]["f1"] for n in NAMES]+[results["DS2_test"]["macro_f1"],results["DS2_test"]["weighted_f1"]]
    fig,ax=plt.subplots(figsize=(10,5));ax.bar(x-w/2,vals1,w,label="DS1 validation");ax.bar(x+w/2,vals2,w,label="DS2 test");ax.set_xticks(x,labels);ax.set_ylim(0,1);ax.set_ylabel("F1");ax.set_title("Held-out performance by split");ax.legend();ax.grid(axis="y",alpha=.25);fig.tight_layout();fig.savefig(os.path.join("outputs","plots","split_metrics_comparison.png"),dpi=160);plt.close(fig)
    for split in ("DS1_validation","DS2_test","pooled_heldout_validation_plus_test"):
        r=results[split];print(f"{split}: n={r['support']} accuracy={r['accuracy']:.4f} macro-F1={r['macro_f1']:.4f} weighted-F1={r['weighted_f1']:.4f} macro-recall={r['macro_recall']:.4f}")
        print("  per-class F1:",", ".join(f"{k}={v['f1']:.4f}" for k,v in r['classes'].items()))

if __name__=="__main__":main()
