/**
 * Backend detection and fallback chain.
 * Tries WebGPU → WebGL → WASM → CPU in order.
 * Returns the best available backend for the current environment.
 */

import type { BackendName } from "./types.js";
import { WebGPUBackend } from "./webgpu.js";
import { WebGLBackend } from "./webgl.js";
import { WASMBackend } from "./wasm.js";
import { CPUBackend } from "./cpu.js";

export interface BackendCapabilities {
  name: BackendName;
  available: boolean;
  reason: string | undefined;
  estimatedThroughput: "fast" | "medium" | "slow" | "very-slow";
  maxModelSize: string;
}

export async function detectBackends(): Promise<BackendCapabilities[]> {
  const results: BackendCapabilities[] = [];

  // WebGPU
  try {
    const available = await WebGPUBackend.isAvailable();
    results.push({
      name: "webgpu",
      available,
      reason: available ? undefined : "navigator.gpu not available or no adapter",
      estimatedThroughput: "fast",
      maxModelSize: "7B (INT4) on 4GB VRAM",
    });
  } catch (e) {
    results.push({
      name: "webgpu",
      available: false,
      reason: String(e),
      estimatedThroughput: "fast",
      maxModelSize: "7B (INT4) on 4GB VRAM",
    });
  }

  // WebGL2
  try {
    const available = WebGLBackend.isAvailable();
    results.push({
      name: "webgl",
      available,
      reason: available ? undefined : "WebGL2 not supported",
      estimatedThroughput: "medium",
      maxModelSize: "3B (INT8) — limited by texture size",
    });
  } catch (e) {
    results.push({
      name: "webgl",
      available: false,
      reason: String(e),
      estimatedThroughput: "medium",
      maxModelSize: "3B (INT8)",
    });
  }

  // WASM (always available in modern browsers)
  results.push({
    name: "wasm",
    available: typeof WebAssembly !== "undefined",
    reason: typeof WebAssembly === "undefined" ? "WebAssembly not supported" : undefined,
    estimatedThroughput: "slow",
    maxModelSize: "1B — limited by JS heap",
  });

  // CPU JS fallback (always available)
  results.push({
    name: "cpu",
    available: true,
    reason: undefined,
    estimatedThroughput: "very-slow",
    maxModelSize: "~500M — very slow, last resort",
  });

  return results;
}

export async function createBestBackend(
  preferred?: BackendName,
): Promise<WebGPUBackend | WebGLBackend | WASMBackend | CPUBackend> {
  const capabilities = await detectBackends();

  const order: BackendName[] = preferred
    ? [preferred, "webgpu", "webgl", "wasm", "cpu"]
    : ["webgpu", "webgl", "wasm", "cpu"];

  // Deduplicate while preserving order
  const seen = new Set<BackendName>();
  const tryOrder = order.filter((b) => {
    if (seen.has(b)) return false;
    seen.add(b);
    return true;
  });

  for (const name of tryOrder) {
    const cap = capabilities.find((c) => c.name === name);
    if (!cap?.available) continue;

    try {
      let backend: WebGPUBackend | WebGLBackend | WASMBackend | CPUBackend;
      switch (name) {
        case "webgpu":
          backend = new WebGPUBackend();
          break;
        case "webgl":
          backend = new WebGLBackend();
          break;
        case "wasm":
          backend = new WASMBackend();
          break;
        default:
          backend = new CPUBackend();
      }
      await backend.initialize();
      console.log(`[AirLLM] Using backend: ${name}`);
      return backend;
    } catch (e) {
      console.warn(`[AirLLM] Backend ${name} failed to initialize: ${e}`);
    }
  }

  // CPUBackend always works
  const cpu = new CPUBackend();
  await cpu.initialize();
  return cpu;
}
