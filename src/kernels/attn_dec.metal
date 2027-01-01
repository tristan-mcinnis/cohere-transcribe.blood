// Decoder KV cache store and GQA/MHA attention kernels: kv_store_1, kv_store_seq, dec_attn.

// Store 1 token's K and V [n_kv_heads * 128] F32 as FP16 into [n_kv_heads, cap, 128] at pos.
// Grid: gx = ceil(head_dim / 128), gy = n_kv_heads, gz = 1; threads: tx = 128, ty = 1, tz = 1.
kernel void kv_store_1(
    const device float *k_in [[buffer(0)]],
    const device float *v_in [[buffer(1)]],
    device half *k_cache [[buffer(2)]],
    device half *v_cache [[buffer(3)]],
    constant KvStoreParams &p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
  const uint d = gid.x, h = gid.y;
  if (d >= p.head_dim || h >= p.n_kv_heads) return;

  const ulong src = ulong(h) * p.head_dim + d;
  const ulong dst = (ulong(h) * p.cap + p.pos) * p.head_dim + d;
  k_cache[dst] = half(k_in[src]);
  v_cache[dst] = half(v_in[src]);
}

// Store t_count frames of K and V [t_count, n_kv_heads * 128] F32 as FP16 into [n_kv_heads, cap, 128] starting at pos.
// Grid: gx = ceil(n_kv_heads * head_dim / 64), gy = ceil(t_count / 4), gz = 1; threads: tx = 64, ty = 4, tz = 1.
kernel void kv_store_seq(
    const device float *k_in [[buffer(0)]],
    const device float *v_in [[buffer(1)]],
    device half *k_cache [[buffer(2)]],
    device half *v_cache [[buffer(3)]],
    constant KvStoreParams &p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
  const uint width = p.n_kv_heads * p.head_dim;
  const uint col = gid.x, t = gid.y;
  if (col >= width || t >= p.t_count) return;

  const uint h = col / p.head_dim;
  const uint d = col % p.head_dim;
  const ulong src = ulong(t) * width + col;
  const ulong dst = (ulong(h) * p.cap + (p.pos + t)) * p.head_dim + d;
  k_cache[dst] = half(k_in[src]);
  v_cache[dst] = half(v_in[src]);
}

// Decoder 1-token GQA/MHA attention over FP16 KV cache [n_kv_heads, cap, 128].
// 1 TG per head (gx = n_heads), ns simdgroups (1..16; e.g. 4 for self-attn -> tx=128, 8 for cross-attn -> tx=256).
// No dynamic threadgroup memory required.
[[max_total_threads_per_threadgroup(512)]]
kernel void dec_attn(
    const device float *q [[buffer(0)]],
    const device half *K [[buffer(1)]],
    const device half *V [[buffer(2)]],
    device float *o [[buffer(3)]],
    constant DecAttnParams &p [[buffer(4)]],
    uint head [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint ns [[simdgroups_per_threadgroup]],
    uint l [[thread_index_in_simdgroup]])
{
  threadgroup float4 red_a[16 * 32];
  threadgroup float2 red_mz[16];
  if (head >= p.n_heads) return;

  const ulong qo = ulong(head) * 128u + 4u * l;
  const uint n = p.kv_len;
  if (n == 0u) {
    if (sg == 0u) *(device packed_float4 *)(o + qo) = packed_float4(0.0f);
    return;
  }

  const uint kv_head = (head * p.n_kv_heads) / p.n_heads;
  const ulong base = ulong(kv_head) * p.cap * 128u;
  const float scale = precise::rsqrt(128.0f);
  const float4 ql = float4(*(const device packed_float4 *)(q + qo)) * scale;

  const device half4 *k = (const device half4 *)(K + base) + l;
  const device half4 *v = (const device half4 *)(V + base) + l;

  const uint t0 = (n * sg) / ns;
  const uint t1 = (n * (sg + 1u)) / ns;
  float4 a = float4(0.0f);
  float m = NEG, z = 0.0f;

  for (uint t = t0; t < t1; t++) {
    const float s = simd_sum(dot(ql, float4(k[ulong(t) * 32u])));
    const float m_new = max(m, s);
    const float alpha = exp(m - m_new);
    const float beta = exp(s - m_new);
    z = z * alpha + beta;
    a = a * alpha + beta * float4(v[ulong(t) * 32u]);
    m = m_new;
  }

  red_a[sg * 32u + l] = a;
  if (l == 0u) red_mz[sg] = float2(m, z);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg == 0u) {
    float M = NEG;
    for (uint g = 0u; g < ns; g++) M = max(M, red_mz[g].x);
    float4 r = float4(0.0f);
    float Z = 0.0f;
    for (uint g = 0u; g < ns; g++) {
      const float2 mz = red_mz[g];
      const float e = (mz.y > 0.0f) ? exp(mz.x - M) : 0.0f;
      r += e * red_a[g * 32u + l];
      Z += e * mz.y;
    }
    *(device packed_float4 *)(o + qo) = packed_float4(r / Z);
  }
}
