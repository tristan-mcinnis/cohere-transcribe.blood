// Shared by every kernel file. The only #include. ASCII only.
#include <metal_stdlib>
using namespace metal;

constant bool FC_BIAS [[function_constant(0)]]; // true: add bias at the store
constant uint FC_ACT  [[function_constant(1)]]; // 0: none, 1: silu
constant uint FC_XA   [[function_constant(2)]]; // lane XOR mask A from lane_map
constant uint FC_XB   [[function_constant(3)]]; // lane XOR mask B from lane_map

// Every param struct uses 32-bit uint words only (floats passed as IEEE-754 u32 bits)
// so Blood can pass &[u32] via ct_enc_u32s with zero padding or alignment ambiguity.

// audio.metal
// [0]=pcm_off_samples, [1]=n_samples, [2]=t_stft
struct StftParams         { uint pcm_off_samples, n_samples, t_stft; };
// [0]=t_stft, [1]=n_mels
struct MelLogParams       { uint t_stft, n_mels; };
// [0]=t_stft, [1]=t_valid, [2]=n_mels
struct MelNormParams      { uint t_stft, t_valid, n_mels; };
// [0]=total_samples, [1]=n_windows, [2]=win_size (1600)
struct RmsParams          { uint total_samples, n_windows, win_size; };

// matmul_enc.metal, matmul_dec.metal
// [0]=n_in, [1]=n_out, [2]=n_rows, [3]=row_bytes
struct MmParams           { uint n_in, n_out, n_rows, row_bytes; };

// conv.metal
// [0]=c_in, [1]=c_out, [2]=t_in, [3]=f_in, [4]=t_out, [5]=f_out, [6]=t_valid_out
struct Conv2dParams       { uint c_in, c_out, t_in, f_in, t_out, f_out, t_valid_out; };
// [0]=c_in (256), [1]=t_enc, [2]=f_in (16)
struct SubTransposeParams { uint c_in, t_enc, f_in; };
// [0]=t_total, [1]=t_valid, [2]=c_out (768)
struct ConvGluParams      { uint t_total, t_valid, c_out; };
// [0]=t_total, [1]=d_model (768), [2]=k_size (9)
struct Conv1dDwParams     { uint t_total, d_model, k_size; };

// attn_enc.metal
// [0]=t_total, [1]=n_heads, [2]=head_dim, [3]=pos_offset, [4]=apply_rope, [5]=eps_bits, [6]=theta_bits
struct QkNormRopeParams   { uint t_total, n_heads, head_dim, pos_offset, apply_rope, eps_bits, theta_bits; };
// [0]=t_total, [1]=t_valid, [2]=n_heads (8), [3]=head_dim (96)
struct EncAttnParams      { uint t_total, t_valid, n_heads, head_dim; };

// attn_dec.metal
// [0]=n_kv_heads, [1]=head_dim (128), [2]=cap, [3]=pos, [4]=t_count
struct KvStoreParams      { uint n_kv_heads, head_dim, cap, pos, t_count; };
// [0]=n_heads (8), [1]=n_kv_heads (4 or 8), [2]=head_dim (128), [3]=cap, [4]=kv_len
struct DecAttnParams      { uint n_heads, n_kv_heads, head_dim, cap, kv_len; };

// ops.metal
// [0]=n_rows, [1]=d_model, [2]=eps_bits
struct RmsNormParams      { uint n_rows, d_model, eps_bits; };
// [0]=n_elems, [1]=scale_bits
struct AddScaledParams    { uint n_elems, scale_bits; };
// [0]=n_elems
struct ElemParams         { uint n_elems; };
// [0]=token_id, [1]=d_dec (1024)
struct EmbedParams        { uint token_id, d_dec; };
// [0]=n_elems (vocab_size = 16384)
struct ArgmaxParams       { uint n_elems; };

// Never -INFINITY: fast math may fold it away.
constant float NEG = -1e30f;
#define UR _Pragma("clang loop unroll(full)")

static inline float sigmoid(float x) { return 1.0f / (1.0f + exp(-x)); }
static inline float silu(float x)    { return x * sigmoid(x); }

// The two elements of an 8x8 tile that this lane holds.
template <typename T> static inline float2 part(T m) {
  return reinterpret_cast<thread float2 &>(m.thread_elements());
}
