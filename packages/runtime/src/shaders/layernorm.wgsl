// RMS Layer Normalization (used by LLaMA, Mistral, Qwen)
// output[i] = (x[i] / rms(x)) * weight[i]
// where rms(x) = sqrt(mean(x^2) + eps)

struct RMSNormParams {
  size: u32,    // hidden dimension
  eps: f32,     // epsilon for numerical stability (typically 1e-5 or 1e-6)
  rows: u32,    // number of rows to normalize (batch * seq_len)
}

@group(0) @binding(0) var<uniform> params: RMSNormParams;
@group(0) @binding(1) var<storage, read> input: array<f32>;   // [rows, size]
@group(0) @binding(2) var<storage, read> weight: array<f32>;  // [size]
@group(0) @binding(3) var<storage, read_write> output: array<f32>; // [rows, size]

var<workgroup> partial_sum: array<f32, 256>;

@compute @workgroup_size(256)
fn rms_norm(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(workgroup_id) wid: vec3<u32>,
) {
  let row = wid.x;
  if (row >= params.rows) { return; }

  let row_offset = row * params.size;
  let tid = lid.x;

  // Accumulate sum of squares in parallel
  var local_sum: f32 = 0.0;
  var i: u32 = tid;
  while (i < params.size) {
    let v = input[row_offset + i];
    local_sum += v * v;
    i += 256u;
  }
  partial_sum[tid] = local_sum;
  workgroupBarrier();

  // Parallel reduction
  var stride: u32 = 128u;
  while (stride > 0u) {
    if (tid < stride) {
      partial_sum[tid] += partial_sum[tid + stride];
    }
    workgroupBarrier();
    stride >>= 1u;
  }

  let rms = sqrt(partial_sum[0] / f32(params.size) + params.eps);
  let inv_rms = 1.0 / rms;

  // Apply normalization and scale
  i = tid;
  while (i < params.size) {
    output[row_offset + i] = (input[row_offset + i] * inv_rms) * weight[i];
    i += 256u;
  }
}

// Standard LayerNorm (used by GPT-2, BERT)
// output[i] = ((x[i] - mean) / std) * weight[i] + bias[i]

struct LayerNormParams {
  size: u32,
  eps: f32,
  rows: u32,
}

@group(1) @binding(0) var<uniform> ln_params: LayerNormParams;
@group(1) @binding(1) var<storage, read> ln_input: array<f32>;
@group(1) @binding(2) var<storage, read> ln_weight: array<f32>;
@group(1) @binding(3) var<storage, read> ln_bias: array<f32>;
@group(1) @binding(4) var<storage, read_write> ln_output: array<f32>;

var<workgroup> ln_partial: array<f32, 256>;

@compute @workgroup_size(256)
fn layer_norm(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(workgroup_id) wid: vec3<u32>,
) {
  let row = wid.x;
  if (row >= ln_params.rows) { return; }

  let row_offset = row * ln_params.size;
  let tid = lid.x;

  // Compute mean
  var local_sum: f32 = 0.0;
  var i: u32 = tid;
  while (i < ln_params.size) {
    local_sum += ln_input[row_offset + i];
    i += 256u;
  }
  ln_partial[tid] = local_sum;
  workgroupBarrier();

  var stride: u32 = 128u;
  while (stride > 0u) {
    if (tid < stride) { ln_partial[tid] += ln_partial[tid + stride]; }
    workgroupBarrier();
    stride >>= 1u;
  }
  let mean = ln_partial[0] / f32(ln_params.size);
  workgroupBarrier();

  // Compute variance
  var local_var: f32 = 0.0;
  i = tid;
  while (i < ln_params.size) {
    let diff = ln_input[row_offset + i] - mean;
    local_var += diff * diff;
    i += 256u;
  }
  ln_partial[tid] = local_var;
  workgroupBarrier();

  stride = 128u;
  while (stride > 0u) {
    if (tid < stride) { ln_partial[tid] += ln_partial[tid + stride]; }
    workgroupBarrier();
    stride >>= 1u;
  }
  let inv_std = 1.0 / sqrt(ln_partial[0] / f32(ln_params.size) + ln_params.eps);

  // Normalize
  i = tid;
  while (i < ln_params.size) {
    let norm = (ln_input[row_offset + i] - mean) * inv_std;
    ln_output[row_offset + i] = norm * ln_weight[i] + ln_bias[i];
    i += 256u;
  }
}
