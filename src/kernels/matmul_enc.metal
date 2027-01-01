// Encoder matmul: Y [n_rows, n_out] = X [n_rows, n_in] * W^T (+ bias, optional silu).
// 64x64 output tiles, PRE_K = 32, 128 threads in 4 simdgroups, padded threadgroup strides.
// Supports FP16 (mm_enc_f16), Q4_64 (mm_enc_q4), and FP32 (mm_enc_f32).

constant uint PRE_R = 64;       // rows of X per threadgroup
constant uint PRE_O = 64;       // output columns per threadgroup
constant uint PRE_K = 32;       // inputs per step
constant uint PRE_KS = 36;      // padded stride for xs (PRE_K + 4) to avoid bank conflicts
constant uint PRE_OS = 68;      // padded stride for ws (PRE_O + 4) to avoid bank conflicts
constant uint PRE_THREADS = 128;

struct PreF16 {
  typedef half T;
  typedef simdgroup_half8x8 M;
  static half4 load(const device uchar *row, uint k) {
    return half4(*(const device packed_half4 *)(row + 2u * k));
  }
};

// Q4_64: 34 bytes per 64 weights = 2-byte FP16 LE scale + 32 bytes packed 4-bit nibbles.
// Low nibble = even index, high nibble = odd index; w = half(int(nibble) - 8) * scale.
struct PreQ4_64 {
  typedef half T;
  typedef simdgroup_half8x8 M;
  static half4 load(const device uchar *row, uint k) {
    const device uchar *blk = row + (k >> 6u) * 34u;
    const half sc = as_type<half>(ushort(ushort(blk[0]) | (ushort(blk[1]) << 8u)));
    const uint bo = 2u + ((k & 63u) >> 1u);
    const uchar b0 = blk[bo];
    const uchar b1 = blk[bo + 1u];
    return half4(
        half(int(b0 & 0xFu) - 8),
        half(int(b0 >> 4u) - 8),
        half(int(b1 & 0xFu) - 8),
        half(int(b1 >> 4u) - 8)) * sc;
  }
};

struct PreF32 {
  typedef float T;
  typedef simdgroup_float8x8 M;
  static float4 load(const device uchar *row, uint k) {
    return float4(*(const device packed_float4 *)(row + 4u * k));
  }
};

template <typename Q>
[[max_total_threads_per_threadgroup(PRE_THREADS)]]
kernel void mm_enc(
    const device uchar *w [[buffer(0)]],
    const device float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant MmParams &p [[buffer(3)]],
    const device float *bias [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
  typedef typename Q::T WT;
  typedef vec<WT, 4> W4;
  threadgroup union {
    struct {
      float xs[PRE_R * PRE_KS];
      WT ws[PRE_K * PRE_OS];
    } k;
    float out[PRE_R * PRE_O];
  } smem;

  const uint o0 = tg.x * PRE_O, r0 = tg.y * PRE_R;
  const uint sr = 32u * (sg / 2u), so = 32u * (sg & 1u);
  simdgroup_float8x8 acc[4][4];
  UR for (uint a = 0u; a < 4u; a++)
    UR for (uint c = 0u; c < 4u; c++) acc[a][c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

  for (uint k = 0u; k < p.n_in; k += PRE_K) {
    UR for (uint i = 0u; i < 4u; i++) {
      const uint e = tid + i * PRE_THREADS;
      const uint r = e / (PRE_K / 4u);
      const uint c = (e % (PRE_K / 4u)) * 4u;
      const bool k_ok = (k + c) < p.n_in;
      const bool x_ok = k_ok && (r0 + r < p.n_rows);
      const bool w_ok = k_ok && (o0 + r < p.n_out);
      const float4 xv = x_ok ? float4(*(const device packed_float4 *)(x + ulong(r0 + r) * p.n_in + k + c)) : float4(0.0f);
      const W4 wv = w_ok ? Q::load(w + ulong(o0 + r) * p.row_bytes, k + c) : W4(0);
      *(threadgroup float4 *)(smem.k.xs + r * PRE_KS + c) = xv;
      smem.k.ws[(c + 0u) * PRE_OS + r] = wv.x;
      smem.k.ws[(c + 1u) * PRE_OS + r] = wv.y;
      smem.k.ws[(c + 2u) * PRE_OS + r] = wv.z;
      smem.k.ws[(c + 3u) * PRE_OS + r] = wv.w;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    UR for (uint kk = 0u; kk < PRE_K; kk += 8u) {
      simdgroup_float8x8 xa[4];
      typename Q::M wb[4];
      UR for (uint a = 0u; a < 4u; a++) simdgroup_load(xa[a], smem.k.xs + (sr + 8u * a) * PRE_KS + kk, PRE_KS);
      UR for (uint c = 0u; c < 4u; c++) simdgroup_load(wb[c], smem.k.ws + kk * PRE_OS + so + 8u * c, PRE_OS);
      UR for (uint a = 0u; a < 4u; a++)
        UR for (uint c = 0u; c < 4u; c++) simdgroup_multiply_accumulate(acc[a][c], xa[a], wb[c], acc[a][c]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  UR for (uint a = 0u; a < 4u; a++)
    UR for (uint c = 0u; c < 4u; c++)
      simdgroup_store(acc[a][c], smem.out + (sr + 8u * a) * PRE_O + so + 8u * c, PRE_O);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint e = tid; e < PRE_R * PRE_O; e += PRE_THREADS) {
    const uint r = e / PRE_O, c = e % PRE_O;
    if (r0 + r < p.n_rows && o0 + c < p.n_out) {
      float v = smem.out[e];
      if (FC_BIAS) v += bias[o0 + c];
      if (FC_ACT == 1u) v = silu(v);
      y[ulong(r0 + r) * p.n_out + o0 + c] = v;
    }
  }
}

template [[host_name("mm_enc_f16")]] kernel void mm_enc<PreF16>(
    const device uchar *, const device float *, device float *, constant MmParams &, const device float *, uint2, uint, uint);
template [[host_name("mm_enc_q4")]] kernel void mm_enc<PreQ4_64>(
    const device uchar *, const device float *, device float *, constant MmParams &, const device float *, uint2, uint, uint);
template [[host_name("mm_enc_f32")]] kernel void mm_enc<PreF32>(
    const device uchar *, const device float *, device float *, constant MmParams &, const device float *, uint2, uint, uint);
