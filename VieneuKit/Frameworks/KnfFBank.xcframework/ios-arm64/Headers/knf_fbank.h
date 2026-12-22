#pragma once
#ifdef __cplusplus
extern "C" {
#endif
// wav: mono float32 @16kHz, n_samples samples.
// out: float32 buffer, row-major (T x 80), mean-normalized log fbank.
// *max_frames: capacity in frames on input; returns T (frames) or <0 error.
int knf_fbank_80(const float* wav, int n_samples, float* out, int* max_frames);
#ifdef __cplusplus
}
#endif
