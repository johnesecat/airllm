/**
 * Pure JavaScript CPU backend — last resort fallback.
 * No GPU, no WASM. Runs entirely in the JS engine.
 * Only practical for tiny models (<500M params) or testing.
 */

import type { Backend } from "./types.js";
import { WASMBackend } from "./wasm.js";

export class CPUBackend implements Backend {
  readonly name = "cpu" as const;
  // Reuse WASM backend's JS implementations
  private ops = new WASMBackend();

  async initialize(): Promise<void> {
    console.warn(
      "[CPU] Running on CPU-only backend. Expect very slow inference. " +
      "Consider a device with WebGPU support for practical use.",
    );
  }

  matmul = this.ops.matmul.bind(this.ops);
  rmsNorm = this.ops.rmsNorm.bind(this.ops);
  softmax = this.ops.softmax.bind(this.ops);
  silu = this.ops.silu.bind(this.ops);

  memoryInfo() {
    return { allocated: 0, peak: 0, unit: "bytes" };
  }
}
