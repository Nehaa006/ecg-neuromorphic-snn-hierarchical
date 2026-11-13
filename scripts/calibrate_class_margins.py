"""Calibrate class-specific Stage-2 margins using DS1 validation only."""
import os,sys,json
import numpy as np,torch,torch.nn.functional as F
ROOT=os.path.abspath(os.path.join(os.path.dirname(__file__),".."));sys.path.insert(0,ROOT);os.chdir(ROOT)
import config
from src.models.rmlp_snn import RecurrentLIFSNN
from sklearn.metrics import classification_report,accuracy_score
DEVICE=torch.device("cuda" if torch.cuda.is_available() else "cpu")
def main():
 X=torch.load(os.path.join(config.DATA_DIR,"X_val.pt"),weights_only=True);y=torch.load(os.path.join(config.DATA_DIR,"y_val.pt"),weights_only=True).numpy()
 c1=torch.load(os.path.join(config.CHECKPOINT_DIR,"stage1_binary_snn.pth"),map_location=DEVICE,weights_only=True);m1=RecurrentLIFSNN(in_features=196,out_features=2,time_steps=config.TIME_STEPS,**c1.get("architecture",{})).to(DEVICE);m1.load_state_dict(c1["model_state_dict"]);m1.eval()
 c2=torch.load(os.path.join(config.CHECKPOINT_DIR,"stage2_arrhythmia_snn.pth"),map_location=DEVICE,weights_only=True);m2=RecurrentLIFSNN(in_features=196,out_features=3,time_steps=config.TIME_STEPS,**c2.get("architecture",{})).to(DEVICE);m2.load_state_dict(c2["model_state_dict"]);m2.eval()
 p1=[];p2=[]
 with torch.no_grad():
  for i in range(0,len(X),128):
   xb=X[i:i+128].to(DEVICE);p1.extend(F.softmax(m1(xb)[0],1)[:,1].cpu().numpy());p2.extend(F.softmax(m2(xb)[0],1).cpu().numpy())
 p1=np.asarray(p1);p2=np.asarray(p2);grid=np.array([.03,.06,.10,.14,.18,.22,.26,.30,.36,.42,.48,.54,.62,.72,.84])
 best=(-1,None,None,None)
 for gate in (.40,.45,.50,.54,.58,.62,.66):
  routed=p1>=gate
  for s in grid:
   for v in grid:
    for f in grid:
     ratio=p2/np.array([s,v,f])[None,:]; cls=ratio.argmax(1)+1; pred=np.where(routed&(ratio.max(1)>=1),cls,0)
     cm=np.bincount(y*4+pred,minlength=16).reshape(4,4);rec=np.diag(cm)/np.maximum(cm.sum(1),1);prec=np.diag(cm)/np.maximum(cm.sum(0),1);f1=2*prec*rec/np.maximum(prec+rec,1e-12);macro=f1.mean()
     if rec[0]>=.90 and macro>best[0]:best=(macro,(float(gate),float(s),float(v),float(f)),pred,cm)
 rep=classification_report(y,best[2],labels=[0,1,2,3],target_names=["N","S","V","F"],output_dict=True,zero_division=0)
 out={"macro_f1":float(best[0]),"gate_threshold":best[1][0],"stage2_class_margins":{"S":best[1][1],"V":best[1][2],"F":best[1][3]},"accuracy":float(accuracy_score(y,best[2])),"classes":{k:{"precision":rep[k]["precision"],"recall":rep[k]["recall"],"f1":rep[k]["f1-score"],"support":rep[k]["support"]} for k in ("N","S","V","F")},"confusion":best[3].tolist(),"used_ds2_for_selection":False}
 os.makedirs("outputs/tables",exist_ok=True)
 with open("outputs/tables/stage2_class_margin_validation.json","w") as f:json.dump(out,f,indent=2)
 th={"stage1_threshold":best[1][0],"stage2_conf_threshold":0.0,"stage2_class_margins":out["stage2_class_margins"],"ds1_validation_macro_f1":out["macro_f1"],"selection":"DS1 validation macro-F1 with N recall >= 0.90; class-specific Stage 2 probability margins","used_ds2_for_selection":False}
 with open("outputs/tables/thresholds_validation.json","w") as f:json.dump(th,f,indent=2)
 print(json.dumps(out,indent=2))
if __name__=="__main__":main()
