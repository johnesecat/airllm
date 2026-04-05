/**
 * Quantization utilities: FP16, INT8, INT4 (GPTQ/AWQ-compatible group quantization).
 *
 * Strategy:
 *   - FP16: store weights as float16, dequantize to f32 before GPU ops
 *   - INT8: symmetric per-channel quantization, scale per output channel
 *   - INT4: asymmetric group quantization (group_size=128), scale+zero per group
 *           packed as 2 values per byte (8 values per u32)
 *
 * The INT4 format is compatible with GPTQ and AWQ quantized models from HF Hub,
 * which is the primary source of quantized models for huihui-ai and similar.
 */

export interface QuantizedTensor {
  data: Uint8Array;       // packed INT4 (2 per byte) or INT8
  scales: Float32Array;   // per-group or per-channel scales
  zeros: Float32Array;    // per-group zero points (INT4 only)
  shape: number[];
  bits: 4 | 8;
  groupSize: number;
}

// ─── INT4 Quantization ────────────────────────────────────────────────────────

/**
 * Quantize a float32 weight matrix to INT4 with group quantization.
 * Used for on-the-fly quantization of FP16/FP32 weights.
 *
 * For pre-quantized GPTQ/AWQ models, weights arrive already quantized —
 * use parseGPTQWeights() instead.
 */
export function quantizeInt4(
  weights: Float32Array,
  shape: number[],
  groupSize = 128,
): QuantizedTensor {
  const [rows, cols] = [shape[0]!, shape[1]!];
  const numGroups = Math.ceil(cols / groupSize);

  const packedData = new Uint8Array(rows * Math.ceil(cols / 2));
  const scales = new Float32Array(rows * numGroups);
  const zeros = new Float32Array(rows * numGroups);

  for (let r = 0; r < rows; r++) {
    for (let g = 0; g < numGroups; g++) {
      const start = g * groupSize;
      const end = Math.min(start + groupSize, cols);

      // Find min/max for this group
      let min = Infinity, max = -Infinity;
      for (let c = start; c < end; c++) {
        const v = weights[r * cols + c]!;
        if (v < min) min = v;
        if (v > max) max = v;
      }

      // Asymmetric quantization: map [min, max] → [0, 15]
      const scale = (max - min) / 15.0;
      const zero = -min / scale;

      scales[r * numGroups + g] = scale;
      zeros[r * numGroups + g] = zero;

      // Pack two INT4 values per byte
      for (let c = start; c < end; c++) {
        const quantized = Math.round(weights[r * cols + c]! / scale + zero);
        const clamped = Math.max(0, Math.min(15, quantized));
        const byteIdx = Math.floor((r * cols + c) / 2);
        const nibblePos = (r * cols + c) % 2;

        if (nibblePos === 0) {
          packedData[byteIdx] = clamped & 0xf;
        } else {
          packedData[byteIdx]! |= (clamped & 0xf) << 4;
        }
      }
    }
  }

  return { data: packedData, scales, zeros, shape, bits: 4, groupSize };
}

/**
 * Dequantize INT4 tensor back to float32 (CPU path, for non-WebGPU backends).
 * The WebGPU path uses the matmul_int4.wgsl shader for on-the-fly dequant.
 */
export function dequantizeInt4(qt: QuantizedTensor): Float32Array {
  const [rows, cols] = [qt.shape[0]!, qt.shape[1]!];
  const numGroups = Math.ceil(cols / qt.groupSize);
  const out = new Float32Array(rows * cols);

  for (let r = 0; r < rows; r++) {
    for (let g = 0; g < numGroups; g++) {
      const scale = qt.scales[r * numGroups + g]!;
      const zero = qt.zeros[r * numGroups + g]!;
      const start = g * qt.groupSize;
      const end = Math.min(start + qt.groupSize, cols);

      for (let c = start; c < end; c++) {
        const flatIdx = r * cols + c;
        const byteIdx = Math.floor(flatIdx / 2);
        const nibblePos = flatIdx % 2;
        const nibble = nibblePos === 0
          ? qt.data[byteIdx]! & 0xf
          : (qt.data[byteIdx]! >> 4) & 0xf;

        out[flatIdx] = (nibble - zero) * scale;
      }
    }
  }

  return out;
}

// ─── INT8 Quantization ────────────────────────────────────────────────────────

/**
 * Symmetric per-channel INT8 quantization.
 * scale[i] = max(|row_i|) / 127
 */
export function quantizeInt8(
  weights: Float32Array,
  shape: number[],
): { data: Int8Array; scales: Float32Array; shape: number[] } {
  const [rows, cols] = [shape[0]!, shape[1]!];
  const data = new Int8Array(rows * cols);
  const scales = new Float32Array(rows);

  for (let r = 0; r < rows; r++) {
    let maxAbs = 0;
    for (let c = 0; c < cols; c++) {
      const v = Math.abs(weights[r * cols + c]!);
      if (v > maxAbs) maxAbs = v;
    }
    const scale = maxAbs / 127.0;
    scales[r] = scale;

    for (let c = 0; c < cols; c++) {
      const q = Math.round(weights[r * cols + c]! / scale);
      data[r * cols + c] = Math.max(-127, Math.min(127, q));
    }
  }

  return { data, scales, shape };
}

export function dequantizeInt8(
  data: Int8Array,
  scales: Float32Array,
  shape: number[],
): Float32Array {
  const [rows, cols] = [shape[0]!, shape[1]!];
  const out = new Float32Array(rows * cols);
  for (let r = 0; r < rows; r++) {
    const scale = scales[r]!;
    for (let c = 0; c < cols; c++) {
      out[r * cols + c] = data[r * cols + c]! * scale;
    }
  }
  return out;
}

// ─── GPTQ / AWQ Weight Parsing ───────────────────────────────────────────────

/**
 * Parse GPTQ-quantized weights from Hugging Face safetensors format.
 * GPTQ stores: qweight (int32 packed), qzeros (int32 packed), scales (fp16)
 *
 * This handles the most common quantized model format on HF Hub.
 */
export interface GPTQWeights {
  qweight: Int32Array;   // [out_features, in_features/8] packed int4
  qzeros: Int32Array;    // [out_features/group_size, in_features/8] packed int4
  scales: Float32Array;  // [out_features/group_size, in_features] fp16→fp32
  g_idx?: Int32Array;    // optional group index for non-contiguous grouping
  bits: number;
  groupSize: number;
}

export function parseGPTQLayer(
  tensors: Map<string, { data: ArrayBuffer; dtype: string }>,
  prefix: string,
): GPTQWeights | null {
  const qweight = tensors.get(`${prefix}.qweight`);
  const qzeros = tensors.get(`${prefix}.qzeros`);
  const scales = tensors.get(`${prefix}.scales`);

  if (!qweight || !qzeros || !scales) return null;

  return {
    qweight: new Int32Array(qweight.data),
    qzeros: new Int32Array(qzeros.data),
    scales: new Float32Array(scales.data), // assume already fp32 converted
    bits: 4,
    groupSize: 128,
  };
}

/**
 * Unpack GPTQ int32-packed weights to float32.
 * Each int32 holds 8 int4 values (for 4-bit quantization).
 */
export function unpackGPTQWeights(gptq: GPTQWeights): Float32Array {
  const { qweight, qzeros, scales, groupSize } = gptq;
  const outFeatures = qweight.length * 8 / (qweight.length / scales[0]!);
  // Simplified unpack — full implementation handles g_idx and non-contiguous groups
  const inFeatures = qweight.length / (outFeatures / 8);
  const out = new Float32Array(outFeatures * inFeatures);

  for (let col = 0; col < outFeatures; col++) {
    for (let row = 0; row < inFeatures; row++) {
      const group = Math.floor(row / groupSize);
      const scale = scales[group * outFeatures + col]!;
      const zero_packed = qzeros[Math.floor(col / 8) + group * Math.ceil(outFeatures / 8)]!;
      const zero_nibble = (zero_packed >> ((col % 8) * 4)) & 0xf;
      const zero = (zero_nibble + 1) * scale; // GPTQ zero convention

      const w_packed = qweight[Math.floor(col / 8) + row * Math.ceil(outFeatures / 8)]!;
      const w_nibble = (w_packed >> ((col % 8) * 4)) & 0xf;

      out[row * outFeatures + col] = w_nibble * scale - zero;
    }
  }

  return out;
}

// ─── Memory Estimation ───────────────────────────────────────────────────────

export interface ModelMemoryEstimate {
  fp32Bytes: number;
  fp16Bytes: number;
  int8Bytes: number;
  int4Bytes: number;
  recommendedQuantization: "fp16" | "int8" | "int4";
  fitsIn4GB: boolean;
  fitsIn8GB: boolean;
}

export function estimateModelMemory(config: {
  numHiddenLayers: number;
  hiddenSize: number;
  intermediateSize: number;
  vocabSize: number;
  numAttentionHeads: number;
  numKeyValueHeads: number;
}): ModelMemoryEstimate {
  const { numHiddenLayers: L, hiddenSize: H, intermediateSize: I, vocabSize: V } = config;

  // Parameter count estimation
  const attnParams = L * (
    H * H +          // q_proj
    H * (H / config.numAttentionHeads * config.numKeyValueHeads) * 2 + // k,v proj (GQA)
    H * H            // o_proj
  );
  const ffnParams = L * (H * I + H * I + I * H); // gate, up, down
  const embParams = V * H * 2; // embed + lm_head
  const normParams = L * H * 2 + H; // layer norms

  const totalParams = attnParams + ffnParams + embParams + normParams;

  const fp32Bytes = totalParams * 4;
  const fp16Bytes = totalParams * 2;
  const int8Bytes = totalParams * 1 + (totalParams / 128) * 4; // data + scales
  const int4Bytes = totalParams * 0.5 + (totalParams / 128) * 8; // data + scales + zeros

  const VRAM_4GB = 4 * 1024 * 1024 * 1024;
  const VRAM_8GB = 8 * 1024 * 1024 * 1024;

  let recommendedQuantization: "fp16" | "int8" | "int4";
  if (fp16Bytes < VRAM_4GB * 0.8) {
    recommendedQuantization = "fp16";
  } else if (int8Bytes < VRAM_4GB * 0.8) {
    recommendedQuantization = "int8";
  } else {
    recommendedQuantization = "int4";
  }

  return {
    fp32Bytes,
    fp16Bytes,
    int8Bytes,
    int4Bytes,
    recommendedQuantization,
    fitsIn4GB: int4Bytes < VRAM_4GB * 0.8,
    fitsIn8GB: int8Bytes < VRAM_8GB * 0.8,
  };
}

export function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 ** 2) return `${(bytes / 1024).toFixed(1)} KB`;
  if (bytes < 1024 ** 3) return `${(bytes / 1024 ** 2).toFixed(1)} MB`;
  return `${(bytes / 1024 ** 3).toFixed(2)} GB`;
}
