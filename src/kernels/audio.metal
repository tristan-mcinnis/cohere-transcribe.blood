// Audio preprocessing kernels: stft_power, mel_log, mel_norm, chunk_rms.

static inline float load_preemph(const device short *pcm, uint pcm_off, uint n_samples, int s) {
  if (s < 0 || s >= int(n_samples)) return 0.0f;
  const ulong idx = ulong(pcm_off) + ulong(s);
  const float x0 = float(pcm[idx]) * (1.0f / 32768.0f);
  if (s == 0) return x0;
  const float xm1 = float(pcm[idx - 1u]) * (1.0f / 32768.0f);
  return x0 - 0.97f * xm1;
}

// Exact 512-point radix-2 DIT FFT matching torch.stft(n_fft=512, hop_length=160,
// win_length=400, center=True, pad_mode="constant") after pre-emphasis 0.97.
// 1 TG of 256 threads per STFT frame t in 0..t_stft-1.
[[max_total_threads_per_threadgroup(256)]]
kernel void stft_power(
    const device short *pcm [[buffer(0)]],
    const device float *hann [[buffer(1)]],
    device float *power [[buffer(2)]],
    constant StftParams &p [[buffer(3)]],
    uint t [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
  threadgroup float re[512];
  threadgroup float im[512];
  if (t >= p.t_stft) return;

  const int base = int(t) * 160 - 256;

  const uint k0 = tid;
  const float w0 = (k0 >= 56u && k0 < 456u) ? hann[k0 - 56u] : 0.0f;
  const float v0 = (w0 != 0.0f) ? load_preemph(pcm, p.pcm_off_samples, p.n_samples, base + int(k0)) * w0 : 0.0f;
  const uint br0 = reverse_bits(k0) >> 23u;
  re[br0] = v0;
  im[br0] = 0.0f;

  const uint k1 = tid + 256u;
  const float w1 = (k1 >= 56u && k1 < 456u) ? hann[k1 - 56u] : 0.0f;
  const float v1 = (w1 != 0.0f) ? load_preemph(pcm, p.pcm_off_samples, p.n_samples, base + int(k1)) * w1 : 0.0f;
  const uint br1 = reverse_bits(k1) >> 23u;
  re[br1] = v1;
  im[br1] = 0.0f;

  threadgroup_barrier(mem_flags::mem_threadgroup);

  // 9 butterfly stages for N = 512.
  for (uint stage = 0u; stage < 9u; stage++) {
    const uint half_len = 1u << stage;
    const uint step = half_len << 1u;
    const uint group = tid >> stage;
    const uint j = tid & (half_len - 1u);
    const uint i0 = group * step + j;
    const uint i1 = i0 + half_len;

    const float angle = -3.14159265358979323846f * float(j) / float(half_len);
    const float wr = precise::cos(angle);
    const float wi = precise::sin(angle);

    const float ur = re[i0], ui = im[i0];
    const float vr = re[i1], vi = im[i1];
    const float tr = wr * vr - wi * vi;
    const float ti = wr * vi + wi * vr;

    re[i0] = ur + tr;
    im[i0] = ui + ti;
    re[i1] = ur - tr;
    im[i1] = ui - ti;

    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  device float *out = power + ulong(t) * 257u;
  out[tid] = re[tid] * re[tid] + im[tid] * im[tid];
  if (tid == 0u) {
    out[256u] = re[256u] * re[256u] + im[256u] * im[256u];
  }
}

// Log mel filterbank: mel[t, m] = log(dot(power[t, 0..256], mel_fb[m, 0..256]) + 2^-24).
// 1 TG of 128 threads per STFT frame t in 0..t_stft-1.
[[max_total_threads_per_threadgroup(128)]]
kernel void mel_log(
    const device float *power [[buffer(0)]],
    const device float *mel_fb [[buffer(1)]],
    device float *mel [[buffer(2)]],
    constant MelLogParams &p [[buffer(3)]],
    uint t [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
  threadgroup float pwr[257];
  if (t >= p.t_stft) return;

  const device float *prow = power + ulong(t) * 257u;
  pwr[tid] = prow[tid];
  pwr[tid + 128u] = prow[tid + 128u];
  if (tid == 0u) pwr[256u] = prow[256u];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid < p.n_mels) {
    const device float *fb = mel_fb + ulong(tid) * 257u;
    float sum = 0.0f;
    for (uint k = 0u; k < 257u; k++) {
      sum += pwr[k] * fb[k];
    }
    mel[ulong(t) * p.n_mels + tid] = precise::log(sum + 5.960464477539063e-8f);
  }
}

// Per-feature normalization in-place over t = 0..t_valid-1, zeroing t >= t_valid.
// Unbiased variance: sum((x - mean)^2) / (t_valid - 1), denominator sqrt(var) + 1e-5f.
// 128 TGs (one per mel bin m), 256 threads/TG.
[[max_total_threads_per_threadgroup(256)]]
kernel void mel_norm(
    device float *mel [[buffer(0)]],
    constant MelNormParams &p [[buffer(1)]],
    uint m [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint l [[thread_index_in_simdgroup]])
{
  threadgroup float red[8];
  if (m >= p.n_mels) return;

  if (p.t_valid <= 1u) {
    for (uint t = tid; t < p.t_stft; t += 256u) {
      mel[ulong(t) * p.n_mels + m] = 0.0f;
    }
    return;
  }

  float sum = 0.0f;
  for (uint t = tid; t < p.t_valid; t += 256u) {
    sum += mel[ulong(t) * p.n_mels + m];
  }
  sum = simd_sum(sum);
  if (l == 0u) red[sg] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = 0.0f;
  for (uint g = 0u; g < 8u; g++) total += red[g];
  const float mean = total / float(p.t_valid);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float sq = 0.0f;
  for (uint t = tid; t < p.t_valid; t += 256u) {
    const float d = mel[ulong(t) * p.n_mels + m] - mean;
    sq += d * d;
  }
  sq = simd_sum(sq);
  if (l == 0u) red[sg] = sq;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float sq_total = 0.0f;
  for (uint g = 0u; g < 8u; g++) sq_total += red[g];
  const float var = sq_total / float(p.t_valid - 1u);
  const float denom = precise::sqrt(var) + 1e-5f;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint t = tid; t < p.t_stft; t += 256u) {
    const ulong idx = ulong(t) * p.n_mels + m;
    mel[idx] = (t < p.t_valid) ? (mel[idx] - mean) / denom : 0.0f;
  }
}

// RMS energy per win_size (1600) sample window for long-audio silence splitting.
// 1 TG of 256 threads per window w in 0..n_windows-1.
[[max_total_threads_per_threadgroup(256)]]
kernel void chunk_rms(
    const device short *pcm [[buffer(0)]],
    device float *rms [[buffer(1)]],
    constant RmsParams &p [[buffer(2)]],
    uint w [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint l [[thread_index_in_simdgroup]])
{
  threadgroup float red[8];
  if (w >= p.n_windows) return;

  const ulong start = ulong(w) * p.win_size;
  const ulong end = min(start + ulong(p.win_size), ulong(p.total_samples));
  const ulong count = (end > start) ? (end - start) : 0u;
  if (count == 0u) {
    if (tid == 0u) rms[w] = 0.0f;
    return;
  }

  float sq = 0.0f;
  for (ulong idx = start + tid; idx < end; idx += 256u) {
    const float x = float(pcm[idx]) * (1.0f / 32768.0f);
    sq += x * x;
  }
  sq = simd_sum(sq);
  if (l == 0u) red[sg] = sq;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    float total = 0.0f;
    for (uint g = 0u; g < 8u; g++) total += red[g];
    rms[w] = precise::sqrt(total / float(count));
  }
}
