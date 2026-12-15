"""Local interactive MIT-BIH waveform viewer with hierarchical SNN detections."""
import os, sys, json, math
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
from urllib.parse import urlparse, parse_qs
import numpy as np
import torch
import torch.nn.functional as F

ROOT=os.path.abspath(os.path.join(os.path.dirname(__file__),"..")); os.chdir(ROOT); sys.path.insert(0,ROOT)
import config
from scripts.preprocess_data import features_for_record, AAMI
from scripts.evaluate_and_plot import load_model
from scripts.split_dataset import DS1, DS2

DEVICE=torch.device("cuda" if torch.cuda.is_available() else "cpu")
S1=load_model(os.path.join(config.CHECKPOINT_DIR,"stage1_binary_snn.pth"),2)
S2=load_model(os.path.join(config.CHECKPOINT_DIR,"stage2_arrhythmia_snn.pth"),3)
scaler_path=os.path.join(config.DATA_DIR,"feature_scaler.pt")
if not os.path.exists(scaler_path):
    raise FileNotFoundError("Run scripts/split_dataset.py before starting the viewer")
scaler=torch.load(scaler_path,map_location="cpu",weights_only=True)
MEAN=scaler["mean"].numpy(); SCALE=np.maximum(scaler["scale"].numpy(),1e-8)
threshold_file=os.path.join("outputs","tables","thresholds_validation.json")
if not os.path.exists(threshold_file):
    raise FileNotFoundError("Run scripts/calibrate_class_margins.py before starting the viewer")
TH=json.load(open(threshold_file,encoding="utf-8"))
TH1=float(TH["stage1_threshold"]); TH2=float(TH["stage2_conf_threshold"])
MARGINS=TH.get("stage2_class_margins")
LABELS=("N","S","V","F"); CACHE={}

def record_result(record_id):
    if record_id in CACHE: return CACHE[record_id]
    features,truth,samples,signal,fs=features_for_record(record_id,return_samples=True)
    if not features: raise ValueError(f"No AAMI beats found in record {record_id}")
    raw=np.asarray(features,dtype=np.float32)
    scaled=((raw.reshape(-1,config.INPUT_DIM)-MEAN)/SCALE).reshape(raw.shape)
    X=torch.from_numpy(scaled.astype(np.float32))
    predictions=[]; final_probs=[]
    with torch.no_grad():
        for start in range(0,len(X),128):
            xb=X[start:start+128].to(DEVICE)
            o1=S1(xb); o1=o1[0] if isinstance(o1,tuple) else o1
            p1=F.softmax(o1,dim=1); route=p1[:,1]>=TH1
            bp=torch.zeros((len(xb),4),device=DEVICE); bp[:,0]=p1[:,0]
            pred=torch.zeros(len(xb),dtype=torch.long,device=DEVICE)
            if route.any():
                o2=S2(xb[route]); o2=o2[0] if isinstance(o2,tuple) else o2
                p2=F.softmax(o2,dim=1); bp[route,1:]=p1[route,1:2]*p2
                if MARGINS:
                    tau=torch.tensor([MARGINS[k] for k in ("S","V","F")],device=DEVICE,dtype=p2.dtype)
                    conf,cls=(p2/tau).max(1); ok=conf>=1.0
                else:
                    conf,cls=p2.max(1); ok=conf>=TH2
                idx=torch.where(route)[0]
                pred[idx[ok]]=cls[ok]+1
            predictions.extend(pred.cpu().tolist()); final_probs.extend(bp.cpu().tolist())
    result={"signal":signal,"fs":float(fs),"samples":samples,"truth":truth,
            "predictions":predictions,"probabilities":final_probs,"duration":len(signal)/float(fs)}
    CACHE.clear(); CACHE[record_id]=result
    return result

class Handler(SimpleHTTPRequestHandler):
    def __init__(self,*args,**kwargs): super().__init__(*args,directory=os.path.join(ROOT,"web_app"),**kwargs)
    def log_message(self,fmt,*args): print("[web] "+fmt%args)
    def send_json(self,status,payload):
        data=json.dumps(payload,separators=(",",":" )).encode("utf-8")
        self.send_response(status); self.send_header("Content-Type","application/json; charset=utf-8")
        self.send_header("Content-Length",str(len(data))); self.send_header("Cache-Control","no-store"); self.end_headers(); self.wfile.write(data)
    def do_GET(self):
        parsed=urlparse(self.path)
        if parsed.path=="/api/records":
            ids=sorted(set(DS1)|set(DS2)); self.send_json(200,{"records":[{"id":r,"split":"DS1" if r in DS1 else "DS2"} for r in ids]}); return
        if parsed.path=="/api/record":
            q=parse_qs(parsed.query)
            try:
                rid=int(q.get("id",["213"])[0]); start=max(0.0,float(q.get("start",["0"])[0])); duration=min(30.0,max(1.0,float(q.get("duration",["10"])[0])))
                row=record_result(rid); start=min(start,max(0.0,row["duration"]-duration)); end=min(row["duration"],start+duration)
                fs=row["fs"]; lo=int(start*fs); hi=min(len(row["signal"]),int(end*fs)); stride=max(1,int(math.ceil((hi-lo)/12000)))
                points=row["signal"][lo:hi:stride].astype(float).tolist()
                beats=[]
                for i,sample in enumerate(row["samples"]):
                    sec=sample/fs
                    if start<=sec<end:
                        pr=row["probabilities"][i]
                        beats.append({"time":sec,"relative_time":sec-start,"sample":sample,
                                      "predicted":LABELS[row["predictions"][i]],"actual":LABELS[row["truth"][i]],
                                      "confidence":float(max(pr)),"probabilities":pr})
                self.send_json(200,{"record":rid,"split":"DS1" if rid in DS1 else "DS2","fs":fs,"start":start,"end":end,
                    "duration":row["duration"],"stride":stride,"signal":points,"beats":beats,
                    "thresholds":{"stage1":TH1,"stage2_confidence":TH2}})
            except Exception as exc: self.send_json(400,{"error":str(exc)})
            return
        return super().do_GET()

def main():
    print(f"ECG SNN viewer: http://127.0.0.1:8000  (thresholds {TH1:.2f}/{TH2:.2f})")
    ThreadingHTTPServer(("127.0.0.1",8000),Handler).serve_forever()

if __name__=="__main__": main()
