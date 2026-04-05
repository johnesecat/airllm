/**
 * WASM backend — uses WebAssembly SIMD for CPU-side tensor ops.
 * Falls back to pure JS if WASM SIMD is unavailable.
 *
 * This backend is used when both WebGPU and WebGL are unavailable.
 * Performance: ~10-50x slower than WebGPU for large models.
 * Practical limit: ~1B parameter models at reasonable speed.
 */

import type { Backend } from "./types.js";

export class WASMBackend implements Backend {
  readonly name = "wasm" as const;
  private simdAvailable = false;

  static async isAvailable(): Promise<boolean> {
    return typeof WebAssembly !== "undefined";
  }

  async initialize(): Promise<void> {
    // Detect WASM SIMD support
    try {
      // SIMD test: v128 type
      const simdTest = new Uint8Array([
        0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
        0x01, 0x05, 0x01, 0x60, 0x00, 0x01, 0x7b, 0x03,
        0x02, 0x01, 0x00, 0x0a, 0x0a, 0x01, 0x08, 0x00,
        0x41, 0x00, 0xfd, 0x0f, 0x00, 0x00, 0x0b,
      ]);
      await WebAssembly.instantiate(simdTest);
      this.simdAvailable = true;
    } catch {
      this.simdAvailable = false;
    }

    console.log(`[WASM] Initialized — SIMD: ${this.simdAvailable}`);
  }

  /**
   * Matrix multiply in pure JS (SIMD path would use compiled WASM).
   * For production, replace with a compiled WASM module (e.g., from ggml-wasm).
   */
  matmul(
    A: Float32Array,
    B: Float32Array,
    M: number,
    K: number,
    N: number,
    C: Float32Array,
  ): void {
    // Blocked matrix multiply for cache efficiency
    const BLOCK = 32;
    C.fill(0);

    for (let i = 0; i < M; i += BLOCK) {
      for (let k = 0; k < K; k += BLOCK) {
        for (let j = 0; j < N; j += BLOCK) {
          const iEnd = Math.min(i + BLOCK, M);
          const kEnd = Math.min(k + BLOCK, K);
          const jEnd = Math.min(j + BLOCK, N);

          for (let ii = i; ii < iEnd; ii++) {
            for (let kk = k; kk < kEnd; kk++) {
              const a = A[ii * K + kk]!;
              for (let jj = j; jj < jEnd; jj++) {
                C[ii * N + jj]! += a * B[kk * N + jj]!;
              }
            }
          }
        }
      }
    }
  }

  /** RMS normalization in JS */
  rmsNorm(
    input: Float32Array,
    weight: Float32Array,
    output: Float32Array,
    size: number,
    eps = 1e-6,
  ): void {
    const rows = input.length / size;
    for (let r = 0; r < rows; r++) {
      const offset = r * size;
      let sumSq = 0;
      for (let i = 0; i < size; i++) {
        const v = input[offset + i]!;
        sumSq += v * v;
      }
      const invRms = 1 / Math.sqrt(sumSq / size + eps);
      for (let i = 0; i < size; i++) {
        output[offset + i] = input[offset + i]! * invRms * weight[i]!;
      }
    }
  }

  /** Softmax in-place */
  softmax(logits: Float32Array, temperature = 1.0): void {
    let max = -Infinity;
    for (let i = 0; i < logits.length; i++) {
      if (logits[i]! > max) max = logits[i]!;
    }
    let sum = 0;
    for (let i = 0; i < logits.length; i++) {
      logits[i] = Math.exp((logits[i]! - max) / temperature);
      sum += logits[i]!;
    }
    for (let i = 0; i < logits.length; i++) {
      logits[i]! /= sum;
    }
  }

  /** SiLU activation */
  silu(x: Float32Array, out: Float32Array): void {
    for (let i = 0; i < x.length; i++) {
      const v = x[i]!;
      out[i] = v / (1 + Math.exp(-v));
    }
  }

  memoryInfo() {
    return { allocated: 0, peak: 0, unit: "bytes" };
  }
}
