// Subsampling Conv2D and FastConformer Conv1D kernels:
// conv2d_stem0, conv2d_dw, conv2d_pw_silu, sub_transpose, conv_glu_mask, conv1d_dw_silu.

// Stem Conv2D: in [T_in, F_in=128] F32, w [256, 1, 3, 3] F32, b [256] F32 -> out [256, T_out, 64] F32.
// stride=2, pad=1. Zeros t_out >= t_valid_out, else applies SiLU.
kernel void conv2d_stem0(
    const device float *x [[buffer(0)]],
    const device float *w [[buffer(1)]],
    const device float *b [[buffer(2)]],
    device float *y [[buffer(3)]],
    constant Conv2dParams &p [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]])
{
  const uint fo = gid.x, to = gid.y, oc = gid.z;
  if (fo >= p.f_out || to >= p.t_out || oc >= p.c_out) return;

  const ulong out_idx = (ulong(oc) * p.t_out + to) * p.f_out + fo;
  if (to >= p.t_valid_out) {
    y[out_idx] = 0.0f;
    return;
  }

  float acc = b[oc];
  const int t_base = int(to) * 2 - 1;
  const int f_base = int(fo) * 2 - 1;
  const device float *wc = w + ulong(oc) * 9u;
  UR for (int kt = 0; kt < 3; kt++) {
    const int ti = t_base + kt;
    if (ti >= 0 && ti < int(p.t_in)) {
      const device float *xrow = x + ulong(ti) * p.f_in;
      UR for (int kf = 0; kf < 3; kf++) {
        const int fi = f_base + kf;
        if (fi >= 0 && fi < int(p.f_in)) {
          acc += xrow[fi] * wc[kt * 3 + kf];
        }
      }
    }
  }
  y[out_idx] = silu(acc);
}

// Depthwise Conv2D: in [256, T_in, F_in] F32, w [256, 3, 3] F32, b [256] F32 -> out [256, T_out, F_out] F32.
// stride=2, pad=1. Zeros t_out >= t_valid_out. NO SiLU (applied after pointwise conv).
kernel void conv2d_dw(
    const device float *x [[buffer(0)]],
    const device float *w [[buffer(1)]],
    const device float *b [[buffer(2)]],
    device float *y [[buffer(3)]],
    constant Conv2dParams &p [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]])
{
  const uint fo = gid.x, to = gid.y, c = gid.z;
  if (fo >= p.f_out || to >= p.t_out || c >= p.c_out) return;

  const ulong out_idx = (ulong(c) * p.t_out + to) * p.f_out + fo;
  if (to >= p.t_valid_out) {
    y[out_idx] = 0.0f;
    return;
  }

  float acc = b[c];
  const int t_base = int(to) * 2 - 1;
  const int f_base = int(fo) * 2 - 1;
  const device float *xc = x + ulong(c) * p.t_in * p.f_in;
  const device float *wc = w + ulong(c) * 9u;
  UR for (int kt = 0; kt < 3; kt++) {
    const int ti = t_base + kt;
    if (ti >= 0 && ti < int(p.t_in)) {
      const device float *xrow = xc + ulong(ti) * p.f_in;
      UR for (int kf = 0; kf < 3; kf++) {
        const int fi = f_base + kf;
        if (fi >= 0 && fi < int(p.f_in)) {
          acc += xrow[fi] * wc[kt * 3 + kf];
        }
      }
    }
  }
  y[out_idx] = acc;
}

// Pointwise 1x1 Conv2D + mask + SiLU: in [c_in, T, F] F32, w [c_out, c_in] F16, b [c_out] F32 -> out [c_out, T, F] F32.
kernel void conv2d_pw_silu(
    const device float *x [[buffer(0)]],
    const device half *w [[buffer(1)]],
    const device float *b [[buffer(2)]],
    device float *y [[buffer(3)]],
    constant Conv2dParams &p [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]])
{
  const uint f = gid.x, t = gid.y, oc = gid.z;
  if (f >= p.f_out || t >= p.t_out || oc >= p.c_out) return;

  const ulong plane = ulong(p.t_out) * p.f_out;
  const ulong tf = ulong(t) * p.f_out + f;
  const ulong out_idx = ulong(oc) * plane + tf;
  if (t >= p.t_valid_out) {
    y[out_idx] = 0.0f;
    return;
  }

  const device half *wrow = w + ulong(oc) * p.c_in;
  float acc = b[oc];
  for (uint ic = 0u; ic < p.c_in; ic++) {
    acc += x[ulong(ic) * plane + tf] * float(wrow[ic]);
  }
  y[out_idx] = silu(acc);
}

// Transpose [c_in=256, T_enc, f_in=16] F32 -> [T_enc, 4096] F32.
kernel void sub_transpose(
    const device float *x [[buffer(0)]],
    device float *y [[buffer(1)]],
    constant SubTransposeParams &p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
  const uint width = p.c_in * p.f_in;
  const uint col = gid.x, t = gid.y;
  if (col >= width || t >= p.t_enc) return;

  const uint c = col / p.f_in;
  const uint f = col % p.f_in;
  y[ulong(t) * width + col] = x[(ulong(c) * p.t_enc + t) * p.f_in + f];
}

// GLU + padding mask: in [T, 2*c_out=1536] F32 -> out [T, c_out=768] F32.
// Zeros t >= t_valid, else x[t, c] * sigmoid(x[t, c_out + c]).
kernel void conv_glu_mask(
    const device float *x [[buffer(0)]],
    device float *y [[buffer(1)]],
    constant ConvGluParams &p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
  const uint c = gid.x, t = gid.y;
  if (c >= p.c_out || t >= p.t_total) return;

  const ulong out_idx = ulong(t) * p.c_out + c;
  if (t >= p.t_valid) {
    y[out_idx] = 0.0f;
    return;
  }

  const ulong in_row = ulong(t) * (2u * p.c_out);
  y[out_idx] = x[in_row + c] * sigmoid(x[in_row + p.c_out + c]);
}

// Depthwise 1D Conv + SiLU: in [T, 768] F32, w [768, 9] F32, b [768] F32 -> out [T, 768] F32.
// pad = k_size / 2 (4 for k_size=9), zeros outside 0..t_total-1.
kernel void conv1d_dw_silu(
    const device float *x [[buffer(0)]],
    const device float *w [[buffer(1)]],
    const device float *b [[buffer(2)]],
    device float *y [[buffer(3)]],
    constant Conv1dDwParams &p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
  const uint c = gid.x, t = gid.y;
  if (c >= p.d_model || t >= p.t_total) return;

  const int pad = int(p.k_size / 2u);
  const device float *wc = w + ulong(c) * p.k_size;
  float acc = b[c];
  for (uint k = 0u; k < p.k_size; k++) {
    const int s = int(t) + int(k) - pad;
    if (s >= 0 && s < int(p.t_total)) {
      acc += x[ulong(s) * p.d_model + c] * wc[k];
    }
  }
  y[ulong(t) * p.d_model + c] = silu(acc);
}
