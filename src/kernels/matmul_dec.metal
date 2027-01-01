// Decoder 1-row GEMV kernels: y [n_out] = x [n_in] * W^T (+ optional bias, optional silu).
// 4 simdgroups x 4 output columns = 16 output columns per threadgroup (128 threads/TG).

// FP16 1-row GEMV. Requires n_in % 4 == 0.
[[max_total_threads_per_threadgroup(128)]]
kernel void mm_dec_f16_r1(
    const device half *w [[buffer(0)]],
    const device float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant MmParams &p [[buffer(3)]],
    const device float *bias [[buffer(4)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint l [[thread_index_in_simdgroup]])
{
  float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  const uint o0 = (tg * 4u + sg) * 4u;
  const uint rs = p.row_bytes / 2u;
  for (uint k = l; k < p.n_in / 4u; k += 32u) {
    const float4 xv = float4(*(const device packed_float4 *)(x + 4u * k));
    UR for (uint i = 0u; i < 4u; i++) {
      if (o0 + i < p.n_out) {
        s[i] += dot(float4(*(const device packed_half4 *)(w + ulong(o0 + i) * rs + 4u * k)), xv);
      }
    }
  }
  UR for (uint i = 0u; i < 4u; i++) {
    float v = simd_sum(s[i]);
    if (l == 0u && o0 + i < p.n_out) {
      if (FC_BIAS) v += bias[o0 + i];
      if (FC_ACT == 1u) v = silu(v);
      y[o0 + i] = v;
    }
  }
}

// Q4_64 1-row GEMV. Requires n_in % 64 == 0, row_bytes = (n_in / 64) * 34.
// Each of the 32 lanes reads 1 packed byte (2 weights) per 64-weight block for coalesced access.
[[max_total_threads_per_threadgroup(128)]]
kernel void mm_dec_q4_r1(
    const device uchar *w [[buffer(0)]],
    const device float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant MmParams &p [[buffer(3)]],
    const device float *bias [[buffer(4)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint l [[thread_index_in_simdgroup]])
{
  float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  const uint o0 = (tg * 4u + sg) * 4u;
  const uint n_blocks = p.n_in >> 6u;
  for (uint bi = 0u; bi < n_blocks; bi++) {
    const float2 xv = float2(*(const device packed_float2 *)(x + bi * 64u + 2u * l));
    const uint blk_off = bi * 34u;
    UR for (uint i = 0u; i < 4u; i++) {
      if (o0 + i < p.n_out) {
        const device uchar *blk = w + ulong(o0 + i) * p.row_bytes + blk_off;
        const float sc = float(as_type<half>(ushort(ushort(blk[0]) | (ushort(blk[1]) << 8u))));
        const uchar b = blk[2u + l];
        const float w0 = float(int(b & 0xFu) - 8);
        const float w1 = float(int(b >> 4u) - 8);
        s[i] += sc * (w0 * xv.x + w1 * xv.y);
      }
    }
  }
  UR for (uint i = 0u; i < 4u; i++) {
    float v = simd_sum(s[i]);
    if (l == 0u && o0 + i < p.n_out) {
      if (FC_BIAS) v += bias[o0 + i];
      if (FC_ACT == 1u) v = silu(v);
      y[o0 + i] = v;
    }
  }
}
