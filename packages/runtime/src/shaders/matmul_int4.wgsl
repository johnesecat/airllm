// INT4 dequantization + matrix multiplication
// Weights stored as packed INT4 (2 values per byte)
// Dequantized on-the-fly during computation
//
// Format: each u32 holds 8 INT4 values
// scale/zero_point stored per group (group_size = 128 typically)

struct MatMulInt4Params {
  M: u32,          // batch * seq_len
  K: u32,          // input features
  N: u32,          // output features
  group_size: u32, // quantization group size (typically 128)
}

@group(0) @binding(0) var<uniform> params: MatMulInt4Params;
@group(0) @binding(1) var<storage, read> input: array<f32>;        // [M, K] fp32
@group(0) @binding(2) var<storage, read> weight_int4: array<u32>;  // [N, K/8] packed
@group(0) @binding(3) var<storage, read> scales: array<f32>;       // [N, K/group_size]
@group(0) @binding(4) var<storage, read> zeros: array<f32>;        // [N, K/group_size]
@group(0) @binding(5) var<storage, read_write> output: array<f32>; // [M, N]

// Unpack 8 INT4 values from a u32
fn unpack_int4(packed: u32, idx: u32) -> f32 {
  let shift = idx * 4u;
  let nibble = (packed >> shift) & 0xFu;
  // Sign extend from 4-bit: values 0-7 are positive, 8-15 are negative
  if (nibble >= 8u) {
    return f32(i32(nibble) - 16);
  }
  return f32(nibble);
}

@compute @workgroup_size(16, 16)
fn main(
  @builtin(global_invocation_id) global_id: vec3<u32>,
) {
  let row = global_id.y; // output row (M dimension)
  let col = global_id.x; // output col (N dimension)

  if (row >= params.M || col >= params.N) {
    return;
  }

  var acc: f32 = 0.0;
  let num_groups = params.K / params.group_size;

  for (var g: u32 = 0u; g < num_groups; g++) {
    let scale = scales[col * num_groups + g];
    let zero = zeros[col * num_groups + g];
    let k_start = g * params.group_size;

    // Process group_size elements
    for (var k: u32 = 0u; k < params.group_size; k += 8u) {
      let k_idx = k_start + k;
      let packed_idx = col * (params.K / 8u) + k_idx / 8u;
      let packed = weight_int4[packed_idx];

      for (var i: u32 = 0u; i < 8u; i++) {
        let w_int4 = unpack_int4(packed, i);
        let w_fp32 = (w_int4 - zero) * scale;
        let x = input[row * params.K + k_idx + i];
        acc += x * w_fp32;
      }
    }
  }

  output[row * params.N + col] = acc;
}
