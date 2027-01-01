// Elementwise, normalization, embedding, argmax, and lane-probe kernels:
// rmsnorm, add_scaled, swiglu, embed_f16, argmax_f32, lane_map.

// RMSNorm: y[row, c] = x[row, c] * rsqrt(mean(x[row]^2) + eps) * w[c].
// Safe when y == x (in-place). 1 TG of 256 threads per row.
[[max_total_threads_per_threadgroup(256)]]
kernel void rmsnorm(
    const device float *x [[buffer(0)]],
    const device float *w [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant RmsNormParams &p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint l [[thread_index_in_simdgroup]])
{
  threadgroup float red[8];
  if (row >= p.n_rows) return;

  const ulong off = ulong(row) * p.d_model;
  float ss = 0.0f;
  for (uint c = tid; c < p.d_model; c += 256u) {
    const float v = x[off + c];
    ss += v * v;
  }
  ss = simd_sum(ss);
  if (l == 0u) red[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float total = 0.0f;
  for (uint g = 0u; g < 8u; g++) total += red[g];
  const float inv = precise::rsqrt(total / float(p.d_model) + as_type<float>(p.eps_bits));

  for (uint c = tid; c < p.d_model; c += 256u) {
    y[off + c] = x[off + c] * inv * w[c];
  }
}

// Residual add with scale: dst[i] += scale * src[i].
kernel void add_scaled(
    device float *dst [[buffer(0)]],
    const device float *src [[buffer(1)]],
    constant AddScaledParams &p [[buffer(2)]],
    uint i [[thread_position_in_grid]])
{
  if (i >= p.n_elems) return;
  dst[i] += as_type<float>(p.scale_bits) * src[i];
}

// SwiGLU activation: out[i] = silu(gate[i]) * up[i].
kernel void swiglu(
    const device float *gate [[buffer(0)]],
    const device float *up [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant ElemParams &p [[buffer(3)]],
    uint i [[thread_position_in_grid]])
{
  if (i >= p.n_elems) return;
  out[i] = silu(gate[i]) * up[i];
}

// Token embedding lookup: out[c] = float(emb[token_id, c]).
kernel void embed_f16(
    const device half *emb [[buffer(0)]],
    device float *out [[buffer(1)]],
    constant EmbedParams &p [[buffer(2)]],
    uint c [[thread_position_in_grid]])
{
  if (c >= p.d_dec) return;
  out[c] = float(emb[ulong(p.token_id) * p.d_dec + c]);
}

static inline bool argmax_better(float v, uint i, float bv, uint bi) {
  return v > bv || (v == bv && i < bi);
}

// Greedy argmax over n_elems F32 logits. 1 TG of 1024 threads.
// Writes out_u32[0] = best_id, out_u32[1] = as_type<uint>(best_val).
[[max_total_threads_per_threadgroup(1024)]]
kernel void argmax_f32(
    const device float *x [[buffer(0)]],
    device uint *out_u32 [[buffer(1)]],
    constant ArgmaxParams &p [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]],
    uint nt [[threads_per_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint ns [[simdgroups_per_threadgroup]],
    uint l [[thread_index_in_simdgroup]])
{
  threadgroup float tv[32];
  threadgroup uint ti[32];

  float bv = NEG;
  uint bi = 0xffffffffu;
  for (uint i = tid; i < p.n_elems; i += nt) {
    const float v = x[i];
    if (argmax_better(v, i, bv, bi)) {
      bv = v;
      bi = i;
    }
  }

  for (uint off = 16u; off > 0u; off >>= 1u) {
    const float ov = simd_shuffle_down(bv, off);
    const uint oi = simd_shuffle_down(bi, off);
    if (argmax_better(ov, oi, bv, bi)) {
      bv = ov;
      bi = oi;
    }
  }
  if (l == 0u) {
    tv[sg] = bv;
    ti[sg] = bi;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid == 0u) {
    float best_v = tv[0];
    uint best_i = ti[0];
    for (uint g = 1u; g < ns; g++) {
      if (argmax_better(tv[g], ti[g], best_v, best_i)) {
        best_v = tv[g];
        best_i = ti[g];
      }
    }
    out_u32[0] = best_i;
    out_u32[1] = as_type<uint>(best_v);
  }
}

// Reports which elements of an 8x8 tile each lane holds. ramp[i] = i, read as an 8x8 tile with
// stride 8, so each value is row * 8 + col. out[lane] is that lane's two values.
kernel void lane_map(
    device float2 *out [[buffer(0)]],
    const device float *ramp [[buffer(1)]],
    uint l [[thread_index_in_simdgroup]])
{
  simdgroup_float8x8 m;
  simdgroup_load(m, ramp, 8);
  out[l] = part(m);
}
