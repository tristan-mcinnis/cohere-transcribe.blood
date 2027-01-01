// Encoder & shared attention kernels: qk_norm_rope, enc_attn.

// In-place per-head RMSNorm + optional half-split RoPE on x [t_total, n_heads * head_dim] F32.
// 1 TG of head_dim threads (96 for enc, 128 for dec; multiple of 32, <= 256) per (head, t).
// Grid: gx = n_heads, gy = t_total, gz = 1; threads: tx = head_dim, ty = 1, tz = 1.
[[max_total_threads_per_threadgroup(256)]]
kernel void qk_norm_rope(
    device float *x [[buffer(0)]],
    const device float *w [[buffer(1)]],
    constant QkNormRopeParams &p [[buffer(2)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint ns [[simdgroups_per_threadgroup]],
    uint l [[thread_index_in_simdgroup]])
{
  threadgroup float red[8];
  threadgroup float buf[256];
  const uint head = tg.x, t = tg.y;
  if (head >= p.n_heads || t >= p.t_total || tid >= p.head_dim) return;

  device float *row = x + (ulong(t) * p.n_heads + head) * p.head_dim;
  const float v = row[tid];
  const float ss = simd_sum(v * v);
  if (l == 0u) red[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float total = 0.0f;
  for (uint g = 0u; g < ns; g++) total += red[g];
  const float inv = precise::rsqrt(total / float(p.head_dim) + as_type<float>(p.eps_bits));
  const float vn = v * inv * w[tid];

  if (p.apply_rope == 0u) {
    row[tid] = vn;
    return;
  }

  buf[tid] = vn;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint half_d = p.head_dim >> 1u;
  if (tid < half_d) {
    const float x0 = buf[tid];
    const float x1 = buf[tid + half_d];
    const float pos = float(p.pos_offset + t);
    const float theta = as_type<float>(p.theta_bits);
    const float denom = precise::pow(theta, float(2u * tid) / float(p.head_dim));
    const float angle = pos / denom;
    const float c = precise::cos(angle);
    const float s = precise::sin(angle);
    row[tid]          = x0 * c - x1 * s;
    row[tid + half_d] = x1 * c + x0 * s;
  }
}

// Bidirectional encoder MHA over q, k, v [T, 8 * 96] -> out [T, 8 * 96] F32.
// 1 TG of 32 threads (1 simdgroup) per (head, t_q).
// Grid: gx = n_heads (8), gy = t_total, gz = 1; threads: tx = 32, ty = 1, tz = 1.
[[max_total_threads_per_threadgroup(32)]]
kernel void enc_attn(
    const device float *q [[buffer(0)]],
    const device float *k [[buffer(1)]],
    const device float *v [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant EncAttnParams &p [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint l [[thread_index_in_simdgroup]])
{
  const uint head = tg.x, t_q = tg.y;
  if (head >= p.n_heads || t_q >= p.t_total) return;

  const ulong stride = ulong(p.n_heads) * 96u;
  const ulong h_off = ulong(head) * 96u;
  const ulong q_off = ulong(t_q) * stride + h_off;

  if (t_q >= p.t_valid || p.t_valid == 0u) {
    out[q_off + l]       = 0.0f;
    out[q_off + l + 32u] = 0.0f;
    out[q_off + l + 64u] = 0.0f;
    return;
  }

  const float scale = precise::rsqrt(96.0f);
  const float q0 = q[q_off + l]       * scale;
  const float q1 = q[q_off + l + 32u] * scale;
  const float q2 = q[q_off + l + 64u] * scale;

  float m = NEG, z = 0.0f;
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;

  for (uint t_k = 0u; t_k < p.t_valid; t_k++) {
    const ulong kv_off = ulong(t_k) * stride + h_off;
    const float k0 = k[kv_off + l];
    const float k1 = k[kv_off + l + 32u];
    const float k2 = k[kv_off + l + 64u];
    const float s = simd_sum(q0 * k0 + q1 * k1 + q2 * k2);
    const float m_new = max(m, s);
    const float alpha = exp(m - m_new);
    const float beta = exp(s - m_new);
    z = z * alpha + beta;
    a0 = a0 * alpha + beta * v[kv_off + l];
    a1 = a1 * alpha + beta * v[kv_off + l + 32u];
    a2 = a2 * alpha + beta * v[kv_off + l + 64u];
    m = m_new;
  }

  const float inv_z = 1.0f / z;
  out[q_off + l]       = a0 * inv_z;
  out[q_off + l + 32u] = a1 * inv_z;
  out[q_off + l + 64u] = a2 * inv_z;
}
