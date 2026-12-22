#pragma once
#ifdef __cplusplus
extern "C" {
#endif
// in: n_in float32 @ in_rate; out: float32 buffer (out_cap capacity).
// Returns output sample count, or <0 on error. HQ quality, matches python-soxr.
int soxr_resample_f32(const float* in, int n_in, double in_rate, double out_rate,
                      float* out, int out_cap);
#ifdef __cplusplus
}
#endif
