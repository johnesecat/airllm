/**
 * @airllm/runtime — public API surface
 */

// Primary API
export { AutoModel, AirLLMModel } from "./model/auto-model.js";
export type { AutoModelOptions } from "./model/auto-model.js";

// Types
export type {
  ModelConfig,
  GenerationConfig,
  DownloadProgress,
  BackendName,
  ArchitectureType,
  QuantizationConfig,
  LayerWeights,
} from "./backend/types.js";

// Backend utilities
export { detectBackends, createBestBackend } from "./backend/fallback.js";
export type { BackendCapabilities } from "./backend/fallback.js";

// Memory utilities
export { estimateModelMemory, formatBytes } from "./ops/quantize.js";
export type { ModelMemoryEstimate } from "./ops/quantize.js";

// Cache
export { ModelCache } from "./cache/indexeddb.js";

// HF Hub client (for advanced use)
export { HFHubClient } from "./loader/hf-hub.js";
export type { HFModelInfo, DownloadOptions } from "./loader/hf-hub.js";

// Safetensors parser (for advanced use)
export { SafetensorsParser } from "./loader/safetensors.js";

// Version
export const VERSION = "0.1.0";
