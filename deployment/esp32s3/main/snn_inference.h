#pragma once

#ifdef __cplusplus
extern "C" {
#endif

// Input is the same standardized dynamic ON/OFF feature tensor used by training:
// [10 time steps][196 features]. Returns 0=N, 1=S, 2=V, 3=F.
int ecg_snn_predict(const float *features_10x196, float class_probs[4],
                    float *stage1_arrhythmia_probability,
                    float *stage2_confidence);

#ifdef __cplusplus
}
#endif
