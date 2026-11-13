"""Export per-output-channel INT8 weights and portable ESP32-S3 inference code."""
import os, sys, json
import copy
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, f1_score, classification_report

ROOT=os.path.abspath(os.path.join(os.path.dirname(__file__),"..")); sys.path.insert(0,ROOT)
import config
from src.models.rmlp_snn import RecurrentLIFSNN

OUT=os.path.join("deployment","esp32s3","main")
LAYERS=("in_proj","rec_layer","hidden_layer","output_layer")
LABELS=("N","S","V","F")

def load_model(path,nout):
    ck=torch.load(path,map_location="cpu",weights_only=True)
    arch=ck.get("architecture",{})
    model=RecurrentLIFSNN(in_features=config.INPUT_DIM,out_features=nout,
                          time_steps=config.TIME_STEPS,**arch)
    model.load_state_dict(ck["model_state_dict"]); model.eval()
    return model,ck,arch

def quantize_layer(layer):
    w=layer.weight.detach().cpu().numpy().astype(np.float32)
    scales=np.maximum(np.max(np.abs(w),axis=1)/127.0,1e-12).astype(np.float32)
    qw=np.clip(np.rint(w/scales[:,None]),-127,127).astype(np.int8)
    return qw,scales,layer.bias.detach().cpu().numpy().astype(np.float32)

def qlinear(x,layer):
    qw,scale,bias=quantize_layer(layer)
    return F.linear(x,torch.from_numpy(qw.astype(np.float32)*scale[:,None]),torch.from_numpy(bias))

def replace_with_qweights(model):
    with torch.no_grad():
        for name in LAYERS:
            layer=getattr(model,name); qw,scale,_=quantize_layer(layer)
            layer.weight.copy_(torch.from_numpy(qw.astype(np.float32)*scale[:,None]))

def cpp_array(name,arr,ctype,per_line=16):
    flat=np.asarray(arr).reshape(-1)
    if ctype=="int8_t": vals=[str(int(x)) for x in flat]
    else: vals=[f"{float(x):.9g}f" for x in flat]
    rows=[", ".join(vals[i:i+per_line]) for i in range(0,len(vals),per_line)]
    return f"static const {ctype} {name}[{len(flat)}] = {{\n  "+",\n  ".join(rows)+"\n};\n"

def main():
    os.makedirs(OUT,exist_ok=True)
    models={"s1":load_model(os.path.join(config.CHECKPOINT_DIR,"stage1_binary_snn.pth"),2),
            "s2":load_model(os.path.join(config.CHECKPOINT_DIR,"stage2_arrhythmia_snn.pth"),3)}
    threshold_path=os.path.join("outputs","tables","thresholds_validation.json")
    thresholds=json.load(open(threshold_path,encoding="utf-8")) if os.path.exists(threshold_path) else {"stage1_threshold":0.85,"stage2_conf_threshold":0.5}
    arrays={}; header=["#pragma once","#include <cstdint>","namespace ecg_snn {",
                      "struct DenseQ { int in_dim; int out_dim; const int8_t* weight; const float* scale; const float* bias; };",""]
    meta={"format":"symmetric per-output-channel int8 weights; float32 activations, bias, and LIF state",
          "input_shape":[config.TIME_STEPS,config.INPUT_DIM],"labels":list(LABELS),
          "time_steps":config.TIME_STEPS,"input_dim":config.INPUT_DIM,"beta":0.25,"threshold":1.0,
          "stage1_threshold":thresholds["stage1_threshold"],"stage2_conf_threshold":thresholds["stage2_conf_threshold"],
          "stage2_class_margins":thresholds.get("stage2_class_margins"),
          "quantized_layers":{}}
    for stage,(model,ck,arch) in models.items():
        stage_meta={"architecture":arch,"out_features":model.num_classes,"layers":{}}
        for name in LAYERS:
            layer=getattr(model,name); qw,sc,bias=quantize_layer(layer)
            prefix=f"{stage}_{name}"
            arrays[prefix+"_w"]=qw; arrays[prefix+"_scale"]=sc; arrays[prefix+"_bias"]=bias
            header.extend([cpp_array(prefix+"_w",qw,"int8_t"),cpp_array(prefix+"_scale",sc,"float"),cpp_array(prefix+"_bias",bias,"float")])
            stage_meta["layers"][name]={"in":layer.in_features,"out":layer.out_features,
                "scale_per_output":sc.tolist(),"weight_shape":list(qw.shape)}
        for name in LAYERS:
            layer=stage_meta["layers"][name]; prefix=f"{stage}_{name}"
            header.append(f"static const DenseQ {prefix} = {{{layer['in']}, {layer['out']}, {prefix}_w, {prefix}_scale, {prefix}_bias}};")
        meta["quantized_layers"][stage]=stage_meta
    header.extend(["static constexpr float kStage1Threshold = %.8ff;"%meta["stage1_threshold"],
                   "static constexpr float kStage2ConfidenceThreshold = %.8ff;"%meta["stage2_conf_threshold"],
                   "static constexpr float kStage2ClassMargins[3] = {%s};" % ", ".join(f"{thresholds['stage2_class_margins'][k]:.8f}f" for k in ("S","V","F")) if thresholds.get("stage2_class_margins") else "static constexpr float kStage2ClassMargins[3] = {0.0f, 0.0f, 0.0f};",
                   "} // namespace ecg_snn",""])
    with open(os.path.join(OUT,"snn_weights_int8.h"),"w",encoding="utf-8") as f: f.write("\n".join(header))
    np.savez_compressed(os.path.join(OUT,"snn_weights_int8.npz"),**arrays)
    with open(os.path.join(OUT,"model_manifest.json"),"w",encoding="utf-8") as f: json.dump(meta,f,indent=2)
    fp_models={stage:copy.deepcopy(items[0]) for stage,items in models.items()}
    for stage,(model,_,_) in models.items():
        replace_with_qweights(model)
        torch.save(model.state_dict(),os.path.join(OUT,f"{stage}_weight_only_int8_simulation.pth"))
    Xtest=torch.load(os.path.join(config.DATA_DIR,"X_test.pt"),map_location="cpu",weights_only=True)
    ytest=torch.load(os.path.join(config.DATA_DIR,"y_test.pt"),map_location="cpu",weights_only=True)
    fixture_idx=int(torch.where(ytest>0)[0][0])
    fixture=Xtest[fixture_idx].numpy()
    with open(os.path.join(OUT,"test_input.h"),"w",encoding="utf-8") as f:
        f.write("#pragma once\nstatic const int kExpectedLabel = %d;\n"%int(ytest[fixture_idx]))
        f.write(cpp_array("kTestFeatures",fixture,"float",per_line=8))
    evaluate_quantized(models,fp_models,thresholds)
    print(f"Exported quantized ESP32-S3 model package to {OUT}")

def evaluate_quantized(models,fp_models,thresholds):
    X=torch.load(os.path.join(config.DATA_DIR,"X_test.pt"),map_location="cpu",weights_only=True)
    y=torch.load(os.path.join(config.DATA_DIR,"y_test.pt"),map_location="cpu",weights_only=True).numpy()
    def run(ms):
        pred=np.zeros(len(y),dtype=np.int64); s1=ms["s1"]; s2=ms["s2"]
        with torch.no_grad():
            for start in range(0,len(X),256):
                xb=X[start:start+256]
                p1=F.softmax(s1(xb)[0],1); route=p1[:,1]>=thresholds["stage1_threshold"]
                if route.any():
                    p2=F.softmax(s2(xb[route])[0],1)
                    if thresholds.get("stage2_class_margins"):
                        tau=torch.tensor([thresholds["stage2_class_margins"][k] for k in ("S","V","F")])
                        conf,cls=(p2/tau).max(1); accepted=conf>=1.0
                    else:
                        conf,cls=p2.max(1); accepted=conf>=thresholds["stage2_conf_threshold"]
                    idx=torch.where(route)[0][accepted]; pred[start+idx.numpy()]=cls[accepted].numpy()+1
        report=classification_report(y,pred,labels=[0,1,2,3],target_names=LABELS,output_dict=True,zero_division=0)
        return {"accuracy":accuracy_score(y,pred),"macro_f1":f1_score(y,pred,labels=[0,1,2,3],average="macro",zero_division=0),
                "weighted_f1":f1_score(y,pred,labels=[0,1,2,3],average="weighted",zero_division=0),
                "per_class":{k:{m:report[k][m] for m in ("precision","recall","f1-score","support")} for k in LABELS}}
    result={"evaluation":"DS2 comparison, per-output-channel INT8 weights vs FP32",
            "thresholds":thresholds,"float32":run(fp_models),"int8_weight_only":run({k:v[0] for k,v in models.items()})}
    os.makedirs(os.path.join("outputs","tables"),exist_ok=True)
    with open(os.path.join("outputs","tables","quantized_ds2_metrics.json"),"w",encoding="utf-8") as f: json.dump(result,f,indent=2)
    with open(os.path.join("outputs","tables","quantized_ds2_metrics.csv"),"w",encoding="utf-8") as f:
        f.write("precision,recall,f1,support,fp32_f1,int8_f1\n")
        for label in LABELS:
            fp=result["float32"]["per_class"][label]; qi=result["int8_weight_only"]["per_class"][label]
            f.write(f"{label},{qi['precision']:.6f},{qi['recall']:.6f},{qi['f1-score']:.6f},{int(qi['support'])},{fp['f1-score']:.6f},{qi['f1-score']:.6f}\n")
    fig,ax=plt.subplots(figsize=(8,4.8)); x=np.arange(4); w=.36
    ax.bar(x-w/2,[result['float32']['per_class'][n]['f1-score'] for n in LABELS],w,label='FP32')
    ax.bar(x+w/2,[result['int8_weight_only']['per_class'][n]['f1-score'] for n in LABELS],w,label='INT8 weights')
    ax.set_xticks(x,LABELS); ax.set_ylim(0,1); ax.set_ylabel('F1'); ax.set_title('DS2 quantization impact'); ax.legend(); ax.grid(axis='y',alpha=.25); fig.tight_layout()
    os.makedirs(os.path.join('outputs','plots'),exist_ok=True); fig.savefig(os.path.join('outputs','plots','quantization_comparison.png'),dpi=160); plt.close(fig)
    print("FP32 vs quantized weights:",json.dumps({k:{m:v[m] for m in ('accuracy','macro_f1','weighted_f1')} for k,v in (("FP32",result['float32']),("INT8",result['int8_weight_only']))},indent=2))

if __name__=="__main__": main()
