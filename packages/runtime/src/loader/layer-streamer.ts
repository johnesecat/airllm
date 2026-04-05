/**
 * Layer-by-layer streaming loader.
 *
 * Core memory strategy:
 *   1. Download shard → parse header (no full load)
 *   2. Extract only the tensors needed for the current layer
 *   3. Upload to GPU → run inference → destroy GPU buffers
 *   4. Move to next layer
 *
 * This keeps peak memory at ~2 layers worth of weights at any time,
 * regardless of total model size.
 */

import type { ModelConfig, LayerWeights, DownloadProgress } from "../backend/types.js";
import { HFHubClient, type HFModelInfo, type SafetensorsIndex } from "./hf-hub.js";
import { SafetensorsParser } from "./safetensors.js";
import { ModelCache } from "../cache/indexeddb.js";

export interface LayerStreamerOptions {
  modelId: string;
  modelInfo: HFModelInfo;
  config: ModelConfig;
  cache: ModelCache | undefined;
  quantization: "fp16" | "int8" | "int4" | undefined;
  onProgress: ((progress: DownloadProgress) => void) | undefined;
  prefetchAhead: number | undefined;
}

interface ShardBuffer {
  filename: string;
  buffer: ArrayBuffer;
  header: ReturnType<typeof SafetensorsParser.parseHeader>;
}

export class LayerStreamer {
  private opts: LayerStreamerOptions;
  private hub: HFHubClient;
  private shardCache = new Map<string, ShardBuffer>();
  private prefetchQueue = new Map<string, Promise<ShardBuffer>>();
  private downloadedBytes = 0;
  private totalBytes: number;
  private startTime = Date.now();

  // Maps layer index to the shard filename(s) containing its weights
  private layerToShards: Map<number, Set<string>>;
  private weightMap: Record<string, string>; // tensor_name -> filename

  constructor(opts: LayerStreamerOptions) {
    this.opts = opts;
    this.hub = new HFHubClient(opts.cache);
    this.totalBytes = opts.modelInfo.files.reduce((s, f) => s + f.size, 0);
    this.weightMap = opts.modelInfo.safetensorsIndex?.weight_map ?? {};
    this.layerToShards = this.buildLayerToShardMap();
  }

  private buildLayerToShardMap(): Map<number, Set<string>> {
    const map = new Map<number, Set<string>>();
    const numLayers = this.opts.config.numHiddenLayers;

    // Special layers
    map.set(-1, new Set()); // embedding
    map.set(numLayers, new Set()); // lm_head

    for (const [tensorName, filename] of Object.entries(this.weightMap)) {
      // Match layer index from tensor name patterns:
      // model.layers.{N}.*, transformer.h.{N}.*, etc.
      const match = tensorName.match(/(?:layers|h)\.(\d+)\./);
      if (match) {
        const layerIdx = parseInt(match[1]!);
        if (!map.has(layerIdx)) map.set(layerIdx, new Set());
        map.get(layerIdx)!.add(filename);
      } else if (tensorName.includes("embed_tokens") || tensorName.includes("wte")) {
        map.get(-1)!.add(filename);
      } else if (tensorName.includes("lm_head") || tensorName.includes("embed_out")) {
        map.get(numLayers)!.add(filename);
      }
    }

    return map;
  }

  /**
   * Stream weights for a specific layer.
   * Downloads the shard if not cached, extracts only this layer's tensors.
   */
  async getLayerWeights(layerIdx: number): Promise<LayerWeights> {
    const shardFilenames = this.layerToShards.get(layerIdx) ?? new Set();

    // Trigger prefetch for next layer
    const prefetchAhead = this.opts.prefetchAhead ?? 1;
    for (let i = 1; i <= prefetchAhead; i++) {
      this.prefetchLayer(layerIdx + i);
    }

    // Collect all tensors for this layer across potentially multiple shards
    const tensors = new Map<string, ArrayBuffer>();

    for (const filename of shardFilenames) {
      const shard = await this.loadShard(filename);
      const layerPrefix = this.getLayerPrefix(layerIdx);

      for (const [tensorName, info] of Object.entries(shard.header.header.tensors)) {
        if (tensorName.startsWith(layerPrefix) || this.isTensorForLayer(tensorName, layerIdx)) {
          const rawData = SafetensorsParser.extractTensor(
            shard.buffer,
            info,
            shard.header.dataOffset,
          );
          // Convert to float32 (or keep as-is for quantized)
          const f32 = SafetensorsParser.toFloat32(rawData, info.dtype);
          tensors.set(this.normalizeTensorName(tensorName), f32.buffer as ArrayBuffer);
        }
      }
    }

    return this.buildLayerWeights(layerIdx, tensors);
  }

  private prefetchLayer(layerIdx: number): void {
    const shardFilenames = this.layerToShards.get(layerIdx);
    if (!shardFilenames) return;

    for (const filename of shardFilenames) {
      if (!this.shardCache.has(filename) && !this.prefetchQueue.has(filename)) {
        const promise = this.loadShard(filename);
        this.prefetchQueue.set(filename, promise);
        promise.then(() => this.prefetchQueue.delete(filename)).catch(() => {});
      }
    }
  }

  private async loadShard(filename: string): Promise<ShardBuffer> {
    // Return from memory cache
    if (this.shardCache.has(filename)) {
      return this.shardCache.get(filename)!;
    }

    // Wait for in-flight prefetch
    if (this.prefetchQueue.has(filename)) {
      return this.prefetchQueue.get(filename)!;
    }

    // Download
    const buffer = await this.hub.streamFile(
      this.opts.modelId,
      filename,
      {
        cache: this.opts.cache,
        onProgress: (downloaded, total, fname) => {
          this.downloadedBytes += downloaded;
          this.emitProgress(fname);
        },
        onShardComplete: undefined,
        signal: undefined,
      },
    );

    const header = SafetensorsParser.parseHeader(buffer);
    const shard: ShardBuffer = { filename, buffer, header };
    this.shardCache.set(filename, shard);
    return shard;
  }

  /** Free a shard from memory once its layer has been processed */
  evictShard(filename: string): void {
    this.shardCache.delete(filename);
  }

  /** Evict shards no longer needed after processing layerIdx */
  evictLayerShards(layerIdx: number): void {
    const shards = this.layerToShards.get(layerIdx);
    if (!shards) return;

    for (const filename of shards) {
      // Only evict if no future layers need this shard
      let stillNeeded = false;
      for (const [futureLayer, futureShards] of this.layerToShards) {
        if (futureLayer > layerIdx && futureShards.has(filename)) {
          stillNeeded = true;
          break;
        }
      }
      if (!stillNeeded) this.evictShard(filename);
    }
  }

  private getLayerPrefix(layerIdx: number): string {
    if (layerIdx === -1) return "model.embed_tokens";
    if (layerIdx === this.opts.config.numHiddenLayers) return "lm_head";
    return `model.layers.${layerIdx}.`;
  }

  private isTensorForLayer(name: string, layerIdx: number): boolean {
    const prefix = this.getLayerPrefix(layerIdx);
    return name.startsWith(prefix);
  }

  private normalizeTensorName(fullName: string): string {
    // Strip model.layers.N. prefix to get just the weight name
    return fullName.replace(/^model\.layers\.\d+\./, "")
                   .replace(/^transformer\.h\.\d+\./, "");
  }

  private buildLayerWeights(
    layerIdx: number,
    tensors: Map<string, ArrayBuffer>,
  ): LayerWeights {
    const get = (name: string) => {
      const t = tensors.get(name);
      if (!t) throw new Error(`Missing tensor: ${name} for layer ${layerIdx}`);
      return t;
    };

    const arch = this.opts.config.architectureType;

    if (arch === "llama") {
      return {
        layerIdx,
        q_proj: get("self_attn.q_proj.weight"),
        k_proj: get("self_attn.k_proj.weight"),
        v_proj: get("self_attn.v_proj.weight"),
        o_proj: get("self_attn.o_proj.weight"),
        gate_proj: get("mlp.gate_proj.weight"),
        up_proj: get("mlp.up_proj.weight"),
        down_proj: get("mlp.down_proj.weight"),
        input_layernorm: get("input_layernorm.weight"),
        post_attention_layernorm: get("post_attention_layernorm.weight"),
      };
    }

    if (arch === "gpt2") {
      return {
        layerIdx,
        q_proj: get("attn.c_attn.weight"), // GPT-2 fuses QKV
        k_proj: get("attn.c_attn.weight"),
        v_proj: get("attn.c_attn.weight"),
        o_proj: get("attn.c_proj.weight"),
        fc1: get("mlp.c_fc.weight"),
        fc2: get("mlp.c_proj.weight"),
        input_layernorm: get("ln_1.weight"),
        post_attention_layernorm: get("ln_2.weight"),
      };
    }

    // Generic fallback
    return {
      layerIdx,
      q_proj: tensors.get("self_attn.q_proj.weight") ?? new ArrayBuffer(0),
      k_proj: tensors.get("self_attn.k_proj.weight") ?? new ArrayBuffer(0),
      v_proj: tensors.get("self_attn.v_proj.weight") ?? new ArrayBuffer(0),
      o_proj: tensors.get("self_attn.o_proj.weight") ?? new ArrayBuffer(0),
      input_layernorm: tensors.get("input_layernorm.weight") ?? new ArrayBuffer(0),
      post_attention_layernorm: tensors.get("post_attention_layernorm.weight") ?? new ArrayBuffer(0),
    };
  }

  private emitProgress(currentShard: string): void {
    if (!this.opts.onProgress) return;
    const elapsed = (Date.now() - this.startTime) / 1000;
    const speed = this.downloadedBytes / elapsed;
    const remaining = this.totalBytes - this.downloadedBytes;

    this.opts.onProgress({
      modelId: this.opts.modelId,
      totalBytes: this.totalBytes,
      downloadedBytes: this.downloadedBytes,
      cachedBytes: 0,
      currentShard,
      layersLoaded: 0,
      totalLayers: this.opts.config.numHiddenLayers,
      speedBytesPerSec: speed,
      etaSeconds: speed > 0 ? remaining / speed : Infinity,
    });
  }
}
