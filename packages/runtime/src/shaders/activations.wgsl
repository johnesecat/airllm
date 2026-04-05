// Activation functions: SiLU (SwiGLU gate), GELU, ReLU
// SwiGLU = SiLU(gate) * up  — used by LLaMA, Mistral, Qwen
// GELU — used by GPT-2, Falcon

struct ActivationParams {
  size: u32,  // total elements
}

@group(0) @binding(0) var<uniform> params: ActivationParams;
@group(0) @binding(1) var<storage, read> gate: array<f32>;  // gate projection
@group(0) @binding(2) var<storage, read> up: array<f32>;    // up projection
@group(0) @binding(3) var<storage, read_write> output: array<f32>;

// SiLU: x * sigmoid(x) = x / (1 + exp(-x))
fn silu(x: f32) -> f32 {
  return x / (1.0 + exp(-x));
}

// SwiGLU: silu(gate) * up
@compute @workgroup_size(256)
fn swiglu(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  if (idx >= params.size) { return; }
  output[idx] = silu(gate[idx]) * up[idx];
}

// GELU approximation (tanh-based, matches HF implementation)
fn gelu(x: f32) -> f32 {
  let c = 0.7978845608028654; // sqrt(2/pi)
  let t = tanh(c * (x + 0.044715 * x * x * x));
  return 0.5 * x * (1.0 + t);
}

@compute @workgroup_size(256)
fn gelu_activation(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  if (idx >= params.size) { return; }
  output[idx] = gelu(gate[idx]);
}

// Fused RoPE (Rotary Position Embedding) — LLaMA/Mistral
// Applied to Q and K before attention

struct RoPEParams {
  head_dim: u32,
  seq_len: u32,
  num_heads: u32,
  base: f32,  // typically 10000.0 (LLaMA) or 1000000.0 (LLaMA3)
}

@group(1) @binding(0) var<uniform> rope_params: RoPEParams;
@group(1) @binding(1) var<storage, read_write> qk: array<f32>; // in-place rotation

@compute @workgroup_size(64)
fn rope(@builtin(global_invocation_id) gid: vec3<u32>) {
  // gid.x = head index, gid.y = position in sequence
  let head = gid.x;
  let pos = gid.y;

  if (head >= rope_params.num_heads || pos >= rope_params.seq_len) { return; }

  let half_dim = rope_params.head_dim / 2u;
  let base_offset = head * rope_params.seq_len * rope_params.head_dim
                  + pos * rope_params.head_dim;

  for (var i: u32 = 0u; i < half_dim; i++) {
    let theta = f32(pos) / pow(rope_params.base, f32(2u * i) / f32(rope_params.head_dim));
    let cos_t = cos(theta);
    let sin_t = sin(theta);

    let x0 = qk[base_offset + i];
    let x1 = qk[base_offset + i + half_dim];

    qk[base_offset + i]            = x0 * cos_t - x1 * sin_t;
    qk[base_offset + i + half_dim] = x0 * sin_t + x1 * cos_t;
  }
}
