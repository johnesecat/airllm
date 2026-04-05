// Scaled dot-product attention with optional causal mask
// Supports both MHA (Multi-Head Attention) and GQA (Grouped Query Attention)
//
// Q: [batch, heads, seq, head_dim]
// K: [batch, kv_heads, seq, head_dim]  (kv_heads <= heads for GQA)
// V: [batch, kv_heads, seq, head_dim]
// Output: [batch, heads, seq, head_dim]

struct AttentionParams {
  batch_size: u32,
  num_heads: u32,
  num_kv_heads: u32,  // For GQA: num_heads / num_kv_heads = groups
  seq_len: u32,
  head_dim: u32,
  scale: f32,         // 1 / sqrt(head_dim)
  causal: u32,        // 1 = causal mask, 0 = full attention
}

@group(0) @binding(0) var<uniform> params: AttentionParams;
@group(0) @binding(1) var<storage, read> Q: array<f32>;
@group(0) @binding(2) var<storage, read> K: array<f32>;
@group(0) @binding(3) var<storage, read> V: array<f32>;
@group(0) @binding(4) var<storage, read_write> output: array<f32>;

// Softmax scores buffer (seq_len x seq_len per head — allocated externally)
@group(0) @binding(5) var<storage, read_write> scores: array<f32>;

fn q_idx(b: u32, h: u32, s: u32, d: u32) -> u32 {
  return b * params.num_heads * params.seq_len * params.head_dim
       + h * params.seq_len * params.head_dim
       + s * params.head_dim + d;
}

fn kv_idx(b: u32, h: u32, s: u32, d: u32) -> u32 {
  return b * params.num_kv_heads * params.seq_len * params.head_dim
       + h * params.seq_len * params.head_dim
       + s * params.head_dim + d;
}

// Phase 1: Compute QK^T scores
@compute @workgroup_size(8, 8)
fn compute_scores(
  @builtin(global_invocation_id) gid: vec3<u32>,
) {
  let b = gid.z;
  let h = gid.y;
  let q_pos = gid.x;

  if (b >= params.batch_size || h >= params.num_heads || q_pos >= params.seq_len) {
    return;
  }

  // GQA: map query head to kv head
  let kv_h = h / (params.num_heads / params.num_kv_heads);

  for (var k_pos: u32 = 0u; k_pos < params.seq_len; k_pos++) {
    // Causal mask: future positions get -inf
    if (params.causal == 1u && k_pos > q_pos) {
      let score_idx = b * params.num_heads * params.seq_len * params.seq_len
                    + h * params.seq_len * params.seq_len
                    + q_pos * params.seq_len + k_pos;
      scores[score_idx] = -1e9;
      continue;
    }

    var dot: f32 = 0.0;
    for (var d: u32 = 0u; d < params.head_dim; d++) {
      dot += Q[q_idx(b, h, q_pos, d)] * K[kv_idx(b, kv_h, k_pos, d)];
    }

    let score_idx = b * params.num_heads * params.seq_len * params.seq_len
                  + h * params.seq_len * params.seq_len
                  + q_pos * params.seq_len + k_pos;
    scores[score_idx] = dot * params.scale;
  }
}

// Phase 2: Softmax + weighted sum of V
@compute @workgroup_size(8, 8)
fn compute_output(
  @builtin(global_invocation_id) gid: vec3<u32>,
) {
  let b = gid.z;
  let h = gid.y;
  let q_pos = gid.x;

  if (b >= params.batch_size || h >= params.num_heads || q_pos >= params.seq_len) {
    return;
  }

  let kv_h = h / (params.num_heads / params.num_kv_heads);
  let score_base = b * params.num_heads * params.seq_len * params.seq_len
                 + h * params.seq_len * params.seq_len
                 + q_pos * params.seq_len;

  // Numerically stable softmax
  var max_score: f32 = -1e9;
  for (var k: u32 = 0u; k < params.seq_len; k++) {
    max_score = max(max_score, scores[score_base + k]);
  }

  var sum_exp: f32 = 0.0;
  for (var k: u32 = 0u; k < params.seq_len; k++) {
    let e = exp(scores[score_base + k] - max_score);
    scores[score_base + k] = e;
    sum_exp += e;
  }

  // Normalize and compute weighted V sum
  for (var d: u32 = 0u; d < params.head_dim; d++) {
    var weighted_sum: f32 = 0.0;
    for (var k: u32 = 0u; k < params.seq_len; k++) {
      let attn_weight = scores[score_base + k] / sum_exp;
      weighted_sum += attn_weight * V[kv_idx(b, kv_h, k, d)];
    }
    output[q_idx(b, h, q_pos, d)] = weighted_sum;
  }
}
