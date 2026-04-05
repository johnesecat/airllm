/**
 * AutoModel — the primary public API for AirLLM.
 *
 * Usage:
 *   const model = await AutoModel.from_pretrained("huihui-ai/Mistral-7B-v0.1-hf", {
 *     quantization: "int4",
 *     onProgress: (p) => console.log(p),
 *   });
 *   for await (const token of model.stream("Hello!")) {
 *     process.stdout.write(token);
 *   }
 *   await model.dispose();
 */

import type { ModelConfig, GenerationConfig, DownloadProgress } from "../backend/types.js";
import { HFHubClient } from "../loader/hf-hub.js";
import { LayerStreamer } from "../loader/layer-streamer.js";
import { SafetensorsParser } from "../loader/safetensors.js";
import { ModelCache } from "../cache/indexeddb.js";
import { BPETokenizer } from "../tokenizer/bpe.js";
import { TransformerEngine } from "./inference.js";
import { estimateModelMemory, formatBytes } from "../ops/quantize.js";
import { createBestBackend } from "../backend/fallback.js";
import type { BackendName } from "../backend/types.js";

export interface AutoModelOptions {
  /** Quantization level. "auto" picks based on available VRAM. */
  quantization?: "fp16" | "int8" | "int4" | "auto";
  /** Backend preference. "auto" tries WebGPU first. */
  device?: BackendName | "auto";
  /** Enable layer-by-layer streaming (recommended for models >3B). */
  lowMemory?: boolean;
  /** Use IndexedDB to cache downloaded shards. */
  cache?: boolean;
  /** Called with download/load progress updates. */
  onProgress?: ((progress: DownloadProgress) => void) | undefined;
  /** Called when each layer finishes loading. */
  onLayerLoad?: ((layerIdx: number, totalLayers: number) => void) | undefined;
  /** Abort signal to cancel loading. */
  signal?: AbortSignal | undefined;
}

export class AirLLMModel {
  private config: ModelConfig;
  private tokenizer: BPETokenizer;
  private engine: TransformerEngine;
  private streamer: LayerStreamer;
  private backendName: BackendName;
  private modelId: string;
  private disposed = false;

  constructor(
    modelId: string,
    config: ModelConfig,
    tokenizer: BPETokenizer,
    engine: TransformerEngine,
    streamer: LayerStreamer,
    backendName: BackendName,
  ) {
    this.modelId = modelId;
    this.config = config;
    this.tokenizer = tokenizer;
    this.engine = engine;
    this.streamer = streamer;
    this.backendName = backendName;
  }

  /**
   * Generate text from a prompt. Returns the full output string.
   */
  async generate(prompt: string, options: GenerationConfig = {}): Promise<string> {
    const tokens: string[] = [];
    for await (const token of this.stream(prompt, options)) {
      tokens.push(token);
    }
    return tokens.join("");
  }

  /**
   * Stream tokens one at a time as they are generated.
   * Each yielded value is a decoded string fragment (may be partial UTF-8).
   */
  async *stream(
    prompt: string,
    options: GenerationConfig = {},
  ): AsyncGenerator<string> {
    if (this.disposed) throw new Error("Model has been disposed");

    const {
      maxNewTokens = 256,
      temperature = 0.7,
      topP = 0.9,
      topK = 50,
      doSample = true,
      onToken,
      onLayerLoad,
    } = options;

    const inputIds = this.tokenizer.encode(prompt, true);
    const { numHiddenLayers } = this.config;

    this.engine.resetCache();

    let currentIds = [...inputIds];
    let generatedCount = 0;

    // Prefill: process the full prompt
    let hidden = await this.runForward(currentIds, 0, onLayerLoad);
    let logits = this.engine.projectToVocab(hidden, currentIds.length);
    let nextToken = this.engine.sample(logits, { temperature, topP, topK, doSample });

    // Decode loop
    while (generatedCount < maxNewTokens) {
      if (this.tokenizer.isEOS(nextToken)) break;

      const decoded = this.tokenizer.decodeToken(nextToken);
      onToken?.(decoded, nextToken);
      yield decoded;

      generatedCount++;
      currentIds = [nextToken];

      // Decode step: single token forward pass
      hidden = await this.runForward(
        currentIds,
        inputIds.length + generatedCount - 1,
        onLayerLoad,
      );
      logits = this.engine.projectToVocab(hidden, 1);
      nextToken = this.engine.sample(logits, { temperature, topP, topK, doSample });
    }
  }

  /**
   * Run a full forward pass through all transformer layers.
   * Streams each layer's weights on demand.
   */
  private async runForward(
    tokenIds: number[],
    posOffset: number,
    onLayerLoad?: (l: number, total: number) => void,
  ): Promise<Float32Array> {
    const { numHiddenLayers } = this.config;
    const seqLen = tokenIds.length;

    // Load embedding layer
    const embWeights = await this.streamer.getLayerWeights(-1);
    // embWeights contains embed_tokens.weight
    // (handled by engine.embed which uses pre-loaded embeddings)

    let hidden = this.engine.embed(tokenIds);

    // Process each transformer layer
    for (let i = 0; i < numHiddenLayers; i++) {
      const weights = await this.streamer.getLayerWeights(i);
      hidden = this.engine.runLayer(hidden, weights, seqLen, posOffset);
      this.streamer.evictLayerShards(i);
      onLayerLoad?.(i + 1, numHiddenLayers);
    }

    return hidden;
  }

  /** Memory usage information */
  memoryInfo(): {
    backend: BackendName;
    modelId: string;
    estimatedWeightsGB: string;
    kvCacheGB: string;
  } {
    const mem = estimateModelMemory(this.config);
    const kvBytes = this.config.numHiddenLayers *
      this.config.numKeyValueHeads *
      2048 * // max seq len
      (this.config.hiddenSize / this.config.numAttentionHeads) *
      4 * 2; // f32, K+V

    return {
      backend: this.backendName,
      modelId: this.modelId,
      estimatedWeightsGB: formatBytes(mem.int4Bytes),
      kvCacheGB: formatBytes(kvBytes),
    };
  }

  /** Free all resources */
  async dispose(): Promise<void> {
    this.disposed = true;
    this.engine.resetCache();
  }
}

export class AutoModel {
  /**
   * Load a model from Hugging Face Hub.
   *
   * @param modelId - HF model ID, e.g. "huihui-ai/Mistral-7B-v0.1-hf"
   * @param options - Loading options
   */
  static async from_pretrained(
    modelId: string,
    options: AutoModelOptions = {},
  ): Promise<AirLLMModel> {
    const {
      quantization = "auto",
      device = "auto",
      lowMemory = true,
      cache: useCache = true,
      onProgress,
      onLayerLoad,
      signal,
    } = options;

    console.log(`[AirLLM] Loading ${modelId}...`);

    // Initialize cache
    let modelCache: ModelCache | undefined;
    if (useCache) {
      modelCache = new ModelCache();
      await modelCache.open();
    }

    // Initialize backend
    const backend = await createBestBackend(device === "auto" ? undefined : device);

    // Fetch model metadata
    const hub = new HFHubClient(modelCache);
    const modelInfo = await hub.getModelInfo(modelId);
    const config = hub.parseModelConfig(modelInfo.config);

    // Determine quantization
    const memEst = estimateModelMemory(config);
    const resolvedQuant = quantization === "auto"
      ? memEst.recommendedQuantization
      : quantization;

    console.log(
      `[AirLLM] Model: ${config.numHiddenLayers}L, ${config.hiddenSize}H, ` +
      `${config.numAttentionHeads}A (${config.architectureType}) | ` +
      `Quantization: ${resolvedQuant} | Backend: ${backend.name}`,
    );
    console.log(
      `[AirLLM] Estimated size: FP16=${formatBytes(memEst.fp16Bytes)}, ` +
      `INT4=${formatBytes(memEst.int4Bytes)}`,
    );

    // Load tokenizer
    const tokenizerJson = await fetch(
      `https://huggingface.co/${modelId}/resolve/main/tokenizer.json`,
    ).then((r) => r.json());

    const tokenizer = BPETokenizer.fromJSON(
      tokenizerJson,
      config.bosTokenId,
      config.eosTokenId,
    );

    // Initialize layer streamer
    const streamer = new LayerStreamer({
      modelId,
      modelInfo,
      config,
      cache: modelCache ?? undefined,
      quantization: resolvedQuant,
      onProgress: onProgress ?? undefined,
      prefetchAhead: lowMemory ? 1 : 2,
    });

    // Initialize inference engine
    const engine = new TransformerEngine(config);
    await engine.initialize();

    // Pre-load embedding and LM head weights (small, keep in memory)
    await preloadPersistentWeights(engine, streamer, modelId, modelInfo, modelCache);

    return new AirLLMModel(
      modelId,
      config,
      tokenizer,
      engine,
      streamer,
      backend.name,
    );
  }

  /** Check if a model is compatible with the current device */
  static async checkCompatibility(modelId: string): Promise<{
    compatible: boolean;
    reason?: string;
    recommendedQuantization: string;
    estimatedLoadTime: string;
  }> {
    const hub = new HFHubClient();
    const info = await hub.getModelInfo(modelId);
    const config = hub.parseModelConfig(info.config);
    const mem = estimateModelMemory(config);

    const hasWebGPU = await (async () => {
      try {
        const nav = navigator as Navigator & { gpu?: { requestAdapter(): Promise<unknown> } };
        return !!await nav.gpu?.requestAdapter();
      } catch { return false; }
    })();

    if (!mem.fitsIn4GB && !hasWebGPU) {
      return {
        compatible: false,
        reason: `Model requires ~${formatBytes(mem.int4Bytes)} (INT4) which exceeds available memory`,
        recommendedQuantization: "int4",
        estimatedLoadTime: "N/A",
      };
    }

    // Rough load time estimate: assume 5 MB/s download
    const downloadBytes = mem.int4Bytes;
    const etaSec = downloadBytes / (5 * 1024 * 1024);

    return {
      compatible: true,
      recommendedQuantization: mem.recommendedQuantization,
      estimatedLoadTime: etaSec < 60
        ? `~${Math.round(etaSec)}s`
        : `~${Math.round(etaSec / 60)}min`,
    };
  }
}

async function preloadPersistentWeights(
  engine: TransformerEngine,
  _streamer: LayerStreamer,
  modelId: string,
  modelInfo: import("../loader/hf-hub.js").HFModelInfo,
  cache: ModelCache | undefined,
): Promise<void> {
  const hub = new HFHubClient(cache);

  // Find the shard containing embed_tokens
  const weightMap = modelInfo.safetensorsIndex?.weight_map ?? {};
  const embedFile = weightMap["model.embed_tokens.weight"] ?? "model.safetensors";
  const lmHeadFile = weightMap["lm_head.weight"] ?? embedFile;

  // Load embedding shard
  const embedBuffer = await hub.streamFile(modelId, embedFile, {
    cache: cache ?? undefined,
    onProgress: undefined,
    onShardComplete: undefined,
    signal: undefined,
  });
  const { header, dataOffset } = SafetensorsParser.parseHeader(embedBuffer);

  const loadTensor = (name: string): Float32Array | null => {
    const info = header.tensors[name];
    if (!info) return null;
    const raw = SafetensorsParser.extractTensor(embedBuffer, info, dataOffset);
    return SafetensorsParser.toFloat32(raw, info.dtype);
  };

  const embedWeight = loadTensor("model.embed_tokens.weight");
  if (embedWeight) engine.setEmbeddings(embedWeight);

  const normWeight = loadTensor("model.norm.weight");
  if (normWeight) engine.setFinalNorm(normWeight);

  // LM head may be in a different shard
  if (lmHeadFile !== embedFile) {
    const lmBuffer = await hub.streamFile(modelId, lmHeadFile, {
      cache: cache ?? undefined,
      onProgress: undefined,
      onShardComplete: undefined,
      signal: undefined,
    });
    const { header: lmHeader, dataOffset: lmOffset } = SafetensorsParser.parseHeader(lmBuffer);
    const lmInfo = lmHeader.tensors["lm_head.weight"];
    if (lmInfo) {
      const raw = SafetensorsParser.extractTensor(lmBuffer, lmInfo, lmOffset);
      engine.setLMHead(SafetensorsParser.toFloat32(raw, lmInfo.dtype));
    }
  } else {
    const lmWeight = loadTensor("lm_head.weight");
    if (lmWeight) engine.setLMHead(lmWeight);
  }
}
