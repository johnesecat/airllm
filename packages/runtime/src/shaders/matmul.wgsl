// Matrix multiplication: C = A @ B
// A: [M, K], B: [K, N], C: [M, N]
// Tiled for cache efficiency with configurable tile size

struct MatMulParams {
  M: u32,
  K: u32,
  N: u32,
  alpha: f32,  // output scale
}

@group(0) @binding(0) var<uniform> params: MatMulParams;
@group(0) @binding(1) var<storage, read> A: array<f32>;
@group(0) @binding(2) var<storage, read> B: array<f32>;
@group(0) @binding(3) var<storage, read_write> C: array<f32>;

const TILE_SIZE: u32 = 16u;

var<workgroup> tileA: array<array<f32, 16>, 16>;
var<workgroup> tileB: array<array<f32, 16>, 16>;

@compute @workgroup_size(16, 16)
fn main(
  @builtin(global_invocation_id) global_id: vec3<u32>,
  @builtin(local_invocation_id) local_id: vec3<u32>,
  @builtin(workgroup_id) group_id: vec3<u32>,
) {
  let row = global_id.y;
  let col = global_id.x;
  let lrow = local_id.y;
  let lcol = local_id.x;

  var acc: f32 = 0.0;
  let num_tiles = (params.K + TILE_SIZE - 1u) / TILE_SIZE;

  for (var t: u32 = 0u; t < num_tiles; t++) {
    // Load tile from A
    let a_col = t * TILE_SIZE + lcol;
    if (row < params.M && a_col < params.K) {
      tileA[lrow][lcol] = A[row * params.K + a_col];
    } else {
      tileA[lrow][lcol] = 0.0;
    }

    // Load tile from B
    let b_row = t * TILE_SIZE + lrow;
    if (b_row < params.K && col < params.N) {
      tileB[lrow][lcol] = B[b_row * params.N + col];
    } else {
      tileB[lrow][lcol] = 0.0;
    }

    workgroupBarrier();

    for (var k: u32 = 0u; k < TILE_SIZE; k++) {
      acc += tileA[lrow][k] * tileB[k][lcol];
    }

    workgroupBarrier();
  }

  if (row < params.M && col < params.N) {
    C[row * params.N + col] = acc * params.alpha;
  }
}
