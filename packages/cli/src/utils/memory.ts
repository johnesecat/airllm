import type { CLIModelInfo } from "./hf.js";

export interface MemoryEstimate {
  fp32: number;
  fp16: number;
  int8: number;
  int4: number;
  recommended: "fp16" | "int8" | "int4";
}

export function estimateMemory(info: CLIModelInfo): MemoryEstimate {
  const { numLayers: L, hiddenSize: H, numHeads, numKVHeads, vocabSize: V } = info;
  if (L === 0 || H === 0) {
    // Fall back to file size if config is unavailable
    const base = info.totalSizeBytes;
    return {
      fp32: base * 2,
      fp16: base,
      int8: base / 2,
      int4: base / 4,
      recommended: "int4",
    };
  }

  const headDim = H / numHeads;
  const I = Math.round(H * 2.67); // SwiGLU intermediate ≈ 8/3 * H
  const attn = L * (H * H + H * numKVHeads * headDim * 2 + H * H);
  const ffn = L * (H * I * 3);
  const emb = V * H * 2;
  const norms = L * H * 2 + H;
  const total = attn + ffn + emb + norms;

  const fp32 = total * 4;
  const fp16 = total * 2;
  const int8 = total + (total / 128) * 4;
  const int4 = total * 0.5 + (total / 128) * 8;

  const VRAM_4GB = 4 * 1024 ** 3;
  let recommended: "fp16" | "int8" | "int4";
  if (fp16 < VRAM_4GB * 0.75) recommended = "fp16";
  else if (int8 < VRAM_4GB * 0.75) recommended = "int8";
  else recommended = "int4";

  return { fp32, fp16, int8, int4, recommended };
}

export function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 ** 2) return `${(bytes / 1024).toFixed(1)} KB`;
  if (bytes < 1024 ** 3) return `${(bytes / 1024 ** 2).toFixed(1)} MB`;
  return `${(bytes / 1024 ** 3).toFixed(2)} GB`;
}
