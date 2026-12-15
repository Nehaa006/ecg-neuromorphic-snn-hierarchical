#include "snn_inference.h"
#include "snn_weights_int8.h"
#include <cmath>
#include <cstring>

using ecg_snn::DenseQ;

static void dense_qw(const float *x, const DenseQ &layer, float *y) {
  for (int o = 0; o < layer.out_dim; ++o) {
    float acc = 0.0f;
    const int8_t *w = layer.weight + o * layer.in_dim;
    for (int i = 0; i < layer.in_dim; ++i) acc += x[i] * static_cast<float>(w[i]);
    y[o] = acc * layer.scale[o] + layer.bias[o];
  }
}

static void run_s1(const float *x, float logits[2]) {
  float mem_r[64]={0}, spk_r[64]={0}, mem_h[32]={0};
  float proj[64], rec_in[128], rec_cur[64], hid_cur[32], out[2];
  logits[0]=logits[1]=0.0f;
  for (int t=0;t<10;++t) {
    dense_qw(x+t*196,ecg_snn::s1_in_proj,proj);
    std::memcpy(rec_in,proj,sizeof(proj));
    std::memcpy(rec_in+64,spk_r,sizeof(spk_r));
    dense_qw(rec_in,ecg_snn::s1_rec_layer,rec_cur);
    for(int i=0;i<64;++i){mem_r[i]=0.25f*mem_r[i]+rec_cur[i];spk_r[i]=mem_r[i]>=1.0f?1.0f:0.0f;mem_r[i]*=(1.0f-spk_r[i]);}
    dense_qw(spk_r,ecg_snn::s1_hidden_layer,hid_cur);
    for(int i=0;i<32;++i){mem_h[i]=0.25f*mem_h[i]+hid_cur[i];float s=mem_h[i]>=1.0f?1.0f:0.0f;mem_h[i]*=(1.0f-s);}
    dense_qw(mem_h,ecg_snn::s1_output_layer,out);
    logits[0]+=out[0]*0.1f;logits[1]+=out[1]*0.1f;
  }
}

static void run_s2(const float *x, float logits[3]) {
  float mem_r[32]={0}, spk_r[32]={0}, mem_h[16]={0};
  float proj[32], rec_in[64], rec_cur[32], hid_cur[16], out[3];
  logits[0]=logits[1]=logits[2]=0.0f;
  for (int t=0;t<10;++t) {
    dense_qw(x+t*196,ecg_snn::s2_in_proj,proj);
    std::memcpy(rec_in,proj,sizeof(proj));
    std::memcpy(rec_in+32,spk_r,sizeof(spk_r));
    dense_qw(rec_in,ecg_snn::s2_rec_layer,rec_cur);
    for(int i=0;i<32;++i){mem_r[i]=0.25f*mem_r[i]+rec_cur[i];spk_r[i]=mem_r[i]>=1.0f?1.0f:0.0f;mem_r[i]*=(1.0f-spk_r[i]);}
    dense_qw(spk_r,ecg_snn::s2_hidden_layer,hid_cur);
    for(int i=0;i<16;++i){mem_h[i]=0.25f*mem_h[i]+hid_cur[i];float s=mem_h[i]>=1.0f?1.0f:0.0f;mem_h[i]*=(1.0f-s);}
    dense_qw(mem_h,ecg_snn::s2_output_layer,out);
    for(int k=0;k<3;++k)logits[k]+=out[k]*0.1f;
  }
}

static void softmax(const float *x,int n,float *p){
  float m=x[0];for(int i=1;i<n;++i)if(x[i]>m)m=x[i];
  float z=0.0f;for(int i=0;i<n;++i){p[i]=std::exp(x[i]-m);z+=p[i];}
  float inv=z>0.0f?1.0f/z:0.0f;for(int i=0;i<n;++i)p[i]*=inv;
}

extern "C" int ecg_snn_predict(const float *features,float probs[4],float *p_arr,float *s2_conf){
  float l1[2],p1[2];run_s1(features,l1);softmax(l1,2,p1);
  if(p_arr)*p_arr=p1[1];if(s2_conf)*s2_conf=0.0f;
  probs[0]=p1[0];probs[1]=probs[2]=probs[3]=0.0f;
  if(p1[1]<ecg_snn::kStage1Threshold)return 0;
  float l2[3],p2[3];run_s2(features,l2);softmax(l2,3,p2);
  float score[3];int cls=0;bool has_margins=ecg_snn::kStage2ClassMargins[0]>0.0f;
  for(int i=0;i<3;++i){score[i]=has_margins?p2[i]/ecg_snn::kStage2ClassMargins[i]:p2[i];if(score[i]>score[cls])cls=i;}
  if(s2_conf)*s2_conf=score[cls];
  for(int i=0;i<3;++i)probs[i+1]=p1[1]*p2[i];
  if(has_margins?score[cls]<1.0f:p2[cls]<ecg_snn::kStage2ConfidenceThreshold)return 0;
  return cls+1;
}
