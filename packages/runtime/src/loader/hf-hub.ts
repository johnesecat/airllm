/**
 * Hugging Face Hub client for browser environments.
 * Handles model config fetching, shard index resolution,
 * and streaming safetensors downloads with resumable support.
 *
 * Uses the HF Hub public API — no authentication required for public models.
 * CORS: HF Hub supports CORS for browser requests.
 */

import type { ModelConfig, ArchitectureType } from "../backend/types.js";
import { ModelCache } from "../cache/indexeddb.js";

const HF_BASE = "https://huggingface.co";
const HF_CDN = "https://cdn-lfs.huggingface.co";

export interface HFModelInfo {
  modelId: string;
  files: HFFileInfo[];
  safetensorsIndex: SafetensorsIndex | undefined;
  config: Record<string, unknown>;
  tokenizerConfig: Record<string, unknown>;
}

export interface HFFileInfo {
  filename: string;
  size: number;
  lfsPointer: { oid: string; size: number } | undefined;
}

export interface SafetensorsIndex {
  metadata: { total_size: number };
  weight_map: Record<string, string>; // tensor_name -> filename
}

export interface DownloadOptions {
  onProgress: ((downloaded: number, total: number, filename: string) => void) | undefined;
  onShardComplete: ((filename: string, bytes: number) => void) | undefined;
  cache: ModelCache | undefined;
  signal: AbortSignal | null | undefined;
}

export class HFHubClient {
  private cache: ModelCache | null;

  constructor(cache?: ModelCache) {
    this.cache = cache ?? null;
  }

  /** Fetch model metadata and file list from HF Hub */
  async getModelInfo(modelId: string): Promise<HFModelInfo> {
    const apiUrl = `${HF_BASE}/api/models/${modelId}`;
    const resp = await fetch(apiUrl);
    if (!resp.ok) {
      throw new Error(`Model not found: ${modelId} (${resp.status})`);
    }
    const data = await resp.json() as {
      siblings?: Array<{ rfilename: string; size?: number; lfs?: { oid: string; size: number } }>;
    };

    const files: HFFileInfo[] = (data.siblings ?? []).map((s) => ({
      filename: s.rfilename,
      size: s.size ?? s.lfs?.size ?? 0,
      lfsPointer: s.lfs,
    }));

    // Fetch config.json
    const config = await this.fetchJson(modelId, "config.json");
    const tokenizerConfig = await this.fetchJson(modelId, "tokenizer_config.json").catch(() => ({}));

    // Fetch safetensors index if sharded
    let safetensorsIndex: SafetensorsIndex | undefined;
    const indexFile = files.find((f) => f.filename === "model.safetensors.index.json");
    if (indexFile) {
      safetensorsIndex = await this.fetchJson(modelId, "model.safetensors.index.json") as unknown as SafetensorsIndex;
    }

    return { modelId, files, safetensorsIndex, config, tokenizerConfig };
  }

  /** Parse HF config.json into our ModelConfig format */
  parseModelConfig(hfConfig: Record<string, unknown>): ModelConfig {
    const arch = this.detectArchitecture(hfConfig);

    return {
      architectureType: arch,
      vocabSize: (hfConfig["vocab_size"] as number) ?? 32000,
      hiddenSize: (hfConfig["hidden_size"] as number) ?? 4096,
      intermediateSize: (hfConfig["intermediate_size"] as number) ?? 11008,
      numHiddenLayers: (hfConfig["num_hidden_layers"] as number) ?? 32,
      numAttentionHeads: (hfConfig["num_attention_heads"] as number) ?? 32,
      numKeyValueHeads: (hfConfig["num_key_value_heads"] as number) ??
        (hfConfig["num_attention_heads"] as number) ?? 32,
      maxPositionEmbeddings: (hfConfig["max_position_embeddings"] as number) ?? 4096,
      rmsNormEps: (hfConfig["rms_norm_eps"] as number) ?? 1e-5,
      ropeTheta: (hfConfig["rope_theta"] as number) ?? 10000.0,
      tieWordEmbeddings: (hfConfig["tie_word_embeddings"] as boolean) ?? false,
      torchDtype: (hfConfig["torch_dtype"] as ModelConfig["torchDtype"]) ?? "float16",
      bosTokenId: (hfConfig["bos_token_id"] as number) ?? 1,
      eosTokenId: (hfConfig["eos_token_id"] as number | number[]) ?? 2,
    };
  }

  private detectArchitecture(config: Record<string, unknown>): ArchitectureType {
    const archs = (config["architectures"] as string[] | undefined) ?? [];
    const modelType = (config["model_type"] as string | undefined) ?? "";

    const archStr = [...archs, modelType].join(" ").toLowerCase();

    if (archStr.includes("llama") || archStr.includes("mistral") ||
        archStr.includes("qwen2") || archStr.includes("deepseek")) {
      return "llama";
    }
    if (archStr.includes("gpt2") || archStr.includes("gpt_2")) return "gpt2";
    if (archStr.includes("falcon") || archStr.includes("rw")) return "falcon";
    if (archStr.includes("phi")) return "phi";
    if (archStr.includes("gemma")) return "gemma";

    return "unknown";
  }

  /**
   * Stream a single file from HF Hub with resumable download support.
   * Returns the complete ArrayBuffer when done.
   */
  async streamFile(
    modelId: string,
    filename: string,
    options: Partial<DownloadOptions> = {},
  ): Promise<ArrayBuffer> {
    const { onProgress, cache, signal } = options;

    // Check cache first
    if (cache) {
      const cached = await cache.getShard(modelId, filename);
      if (cached) {
        onProgress?.(cached.byteLength, cached.byteLength, filename);
        return cached;
      }
    }

    const url = `${HF_BASE}/${modelId}/resolve/main/${filename}`;

    // Check for partial download to resume
    let rangeStart = 0;
    let existingData: Uint8Array | null = null;

    if (cache) {
      const partial = await cache.getPartialInfo(modelId, filename);
      if (partial) {
        rangeStart = partial.downloadedBytes;
        existingData = new Uint8Array(partial.data);
        console.log(`[HF] Resuming ${filename} from byte ${rangeStart}`);
      }
    }

    const headers: Record<string, string> = {};
    if (rangeStart > 0) {
      headers["Range"] = `bytes=${rangeStart}-`;
    }

    const fetchInit: RequestInit = { headers };
    if (signal != null) fetchInit.signal = signal;
    const resp = await fetch(url, fetchInit);
    if (!resp.ok && resp.status !== 206) {
      throw new Error(`Failed to fetch ${filename}: ${resp.status} ${resp.statusText}`);
    }

    const contentLength = parseInt(resp.headers.get("content-length") ?? "0");
    const totalSize = rangeStart + contentLength;

    const reader = resp.body!.getReader();
    const chunks: Uint8Array[] = existingData ? [existingData] : [];
    let downloaded = rangeStart;

    // Periodic cache writes for resumability (every 10MB)
    const CACHE_INTERVAL = 10 * 1024 * 1024;
    let lastCacheWrite = rangeStart;

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;

      chunks.push(value);
      downloaded += value.byteLength;
      onProgress?.(downloaded, totalSize, filename);

      // Write partial progress to cache
      if (cache && downloaded - lastCacheWrite >= CACHE_INTERVAL) {
        const partial = mergeChunks(chunks, downloaded);
        await cache.putPartialShard(modelId, filename, partial.buffer, totalSize);
        lastCacheWrite = downloaded;
      }
    }

    const result = mergeChunks(chunks, downloaded);

    // Store complete shard in cache
    if (cache) {
      await cache.putShard(modelId, filename, result.buffer);
    }

    options.onShardComplete?.(filename, result.byteLength);
    return result.buffer;
  }

  /**
   * Get the list of safetensors shards for a model, ordered for streaming.
   * Returns filenames in the order they should be downloaded.
   */
  getShardOrder(info: HFModelInfo): string[] {
    const files = info.files.map((f) => f.filename);

    // Single file model
    if (files.includes("model.safetensors")) {
      return ["model.safetensors"];
    }

    // Sharded model — sort numerically
    const shards = files
      .filter((f) => f.match(/model-\d+-of-\d+\.safetensors$/))
      .sort((a, b) => {
        const numA = parseInt(a.match(/model-(\d+)-of/)?.[1] ?? "0");
        const numB = parseInt(b.match(/model-(\d+)-of/)?.[1] ?? "0");
        return numA - numB;
      });

    if (shards.length > 0) return shards;

    // pytorch_model shards (older format)
    return files
      .filter((f) => f.match(/pytorch_model-\d+-of-\d+\.bin$/))
      .sort();
  }

  private async fetchJson(modelId: string, filename: string): Promise<Record<string, unknown>> {
    const url = `${HF_BASE}/${modelId}/resolve/main/${filename}`;
    const resp = await fetch(url);
    if (!resp.ok) throw new Error(`Failed to fetch ${filename}: ${resp.status}`);
    return resp.json() as Promise<Record<string, unknown>>;
  }
}

function mergeChunks(chunks: Uint8Array[], totalBytes: number): { buffer: ArrayBuffer; byteLength: number } {
  const result = new Uint8Array(totalBytes);
  let offset = 0;
  for (const chunk of chunks) {
    result.set(chunk, offset);
    offset += chunk.byteLength;
  }
  // Slice to get a plain ArrayBuffer (not SharedArrayBuffer)
  return { buffer: result.buffer.slice(0) as ArrayBuffer, byteLength: result.byteLength };
}
