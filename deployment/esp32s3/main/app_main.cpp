#include "snn_inference.h"
#include "esp_log.h"
#include "test_input.h"

extern "C" void app_main(void) {
  float probs[4], p_arr=0.0f, s2_conf=0.0f;
  int pred=ecg_snn_predict(kTestFeatures,probs,&p_arr,&s2_conf);
  ESP_LOGI("ECG_SNN","prediction=%d (N/S/V/F), expected=%d, p_arr=%.4f, p2=%.4f",
           pred,kExpectedLabel,p_arr,s2_conf);
  ESP_LOGI("ECG_SNN","probs N=%.4f S=%.4f V=%.4f F=%.4f",
           probs[0],probs[1],probs[2],probs[3]);
}
