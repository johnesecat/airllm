/**
 * KV Cache manager with compression and eviction.
 *
 * Stores key/value tensors from attention layers across generation steps.
 * Without a KV cache, every token requires re-computing all previous layers
 * from scratch — O(n²) cost. With cache, each new token is O(n).
 *
 * Memory layout: [batch, num_kv_heads, seq_len, head_dim]
 *
 * Eviction strategies:
 *   - sliding_window: keep only the last N tokens (Mistral-style)
 *   - sink_tokens: keep first K tokens + last N tokens (StreamingLLM)
 *   - full: keep everything (limited by maxSeqLen)
 */

export type EvictionStrategy = "full" | "sliding_window" | "sink_tokens";

export interface KVCacheConfig {
  numLayers: number;
  numKVHeads: number;
  headDim: number;
  maxSeqLen: number;
  evictionStrategy: EvictionStrategy;
  windowSize?: number;   // for sliding_window
  sinkTokens?: number;   // for sink_tokens (typically 4)
  dtype?: "f32" | "f16";
}

export interface LayerKVCache {
  keys: Float32Array;    // [num_kv_heads, maxSeqLen, head_dim]
  values: Float32Array;  // [num_kv_heads, maxSeqLen, head_dim]
  currentLen: number;    // how many positions are filled
}

export class KVCacheManager {
  private config: KVCacheConfig;
  private cache: LayerKVCache[];
  private totalAllocatedBytes: number;

  constructor(config: KVCacheConfig) {
    this.config = config;
    this.cache = [];
    this.totalAllocatedBytes = 0;
    this.allocate();
  }

  private allocate(): void {
    const { numLayers, numKVHeads, maxSeqLen, headDim } = this.config;
    const elementsPerLayer = numKVHeads * maxSeqLen * headDim;
    const bytesPerLayer = elementsPerLayer * 4 * 2; // keys + values, f32

    for (let i = 0; i < numLayers; i++) {
      this.cache.push({
        keys: new Float32Array(elementsPerLayer),
        values: new Float32Array(elementsPerLayer),
        currentLen: 0,
      });
    }

    this.totalAllocatedBytes = bytesPerLayer * numLayers;
    console.log(`[KVCache] Allocated ${(this.totalAllocatedBytes / 1e6).toFixed(1)} MB`);
  }

  /** Write new K/V vectors for a layer at the current position */
  update(
    layerIdx: number,
    newKeys: Float32Array,   // [num_kv_heads, new_tokens, head_dim]
    newValues: Float32Array, // [num_kv_heads, new_tokens, head_dim]
    newTokenCount: number,
  ): void {
    const layer = this.cache[layerIdx];
    if (!layer) throw new Error(`Invalid layer index: ${layerIdx}`);

    const { numKVHeads, headDim, maxSeqLen } = this.config;
    const newLen = layer.currentLen + newTokenCount;

    if (newLen > maxSeqLen) {
      this.evict(layerIdx, newTokenCount);
    }

    const writePos = layer.currentLen;
    for (let h = 0; h < numKVHeads; h++) {
      for (let t = 0; t < newTokenCount; t++) {
        const srcOffset = h * newTokenCount * headDim + t * headDim;
        const dstOffset = h * maxSeqLen * headDim + (writePos + t) * headDim;
        layer.keys.set(newKeys.subarray(srcOffset, srcOffset + headDim), dstOffset);
        layer.values.set(newValues.subarray(srcOffset, srcOffset + headDim), dstOffset);
      }
    }

    layer.currentLen = Math.min(writePos + newTokenCount, maxSeqLen);
  }

  /** Get the current K/V cache for a layer (view, not copy) */
  get(layerIdx: number): { keys: Float32Array; values: Float32Array; seqLen: number } {
    const layer = this.cache[layerIdx];
    if (!layer) throw new Error(`Invalid layer index: ${layerIdx}`);

    const { numKVHeads, headDim, maxSeqLen } = this.config;
    const seqLen = layer.currentLen;

    // Return a view of only the filled portion
    const keysView = new Float32Array(numKVHeads * seqLen * headDim);
    const valuesView = new Float32Array(numKVHeads * seqLen * headDim);

    for (let h = 0; h < numKVHeads; h++) {
      const srcOffset = h * maxSeqLen * headDim;
      const dstOffset = h * seqLen * headDim;
      keysView.set(layer.keys.subarray(srcOffset, srcOffset + seqLen * headDim), dstOffset);
      valuesView.set(layer.values.subarray(srcOffset, srcOffset + seqLen * headDim), dstOffset);
    }

    return { keys: keysView, values: valuesView, seqLen };
  }

  private evict(layerIdx: number, neededSlots: number): void {
    const layer = this.cache[layerIdx]!;
    const { evictionStrategy, windowSize = 512, sinkTokens = 4 } = this.config;
    const { numKVHeads, headDim, maxSeqLen } = this.config;

    switch (evictionStrategy) {
      case "sliding_window": {
        // Keep the last (windowSize - neededSlots) tokens
        const keepFrom = layer.currentLen - (windowSize - neededSlots);
        if (keepFrom <= 0) return;

        for (let h = 0; h < numKVHeads; h++) {
          const base = h * maxSeqLen * headDim;
          const keepLen = layer.currentLen - keepFrom;
          // Shift tokens left
          layer.keys.copyWithin(base, base + keepFrom * headDim, base + layer.currentLen * headDim);
          layer.values.copyWithin(base, base + keepFrom * headDim, base + layer.currentLen * headDim);
          layer.currentLen = keepLen;
        }
        break;
      }

      case "sink_tokens": {
        // Keep first sinkTokens + last (windowSize - sinkTokens - neededSlots) tokens
        const keepRecent = windowSize - sinkTokens - neededSlots;
        const keepFrom = layer.currentLen - keepRecent;

        for (let h = 0; h < numKVHeads; h++) {
          const base = h * maxSeqLen * headDim;
          // Copy recent tokens to position after sink tokens
          const sinkEnd = sinkTokens * headDim;
          const recentSrc = base + keepFrom * headDim;
          const recentDst = base + sinkEnd;
          const recentLen = keepRecent * headDim;

          layer.keys.copyWithin(recentDst, recentSrc, recentSrc + recentLen);
          layer.values.copyWithin(recentDst, recentSrc, recentSrc + recentLen);
        }
        layer.currentLen = sinkTokens + keepRecent;
        break;
      }

      default:
        // Full strategy: just truncate (lose oldest tokens)
        layer.currentLen = Math.max(0, maxSeqLen - neededSlots);
    }
  }

  /** Reset cache for a new conversation */
  clear(): void {
    for (const layer of this.cache) {
      layer.currentLen = 0;
      // Don't zero the arrays — currentLen tracks valid data
    }
  }

  /** Reset a single layer's cache */
  clearLayer(layerIdx: number): void {
    const layer = this.cache[layerIdx];
    if (layer) layer.currentLen = 0;
  }

  get currentSeqLen(): number {
    return this.cache[0]?.currentLen ?? 0;
  }

  get memoryBytes(): number {
    return this.totalAllocatedBytes;
  }

  /** Estimate KV cache size for given config */
  static estimateSize(config: Omit<KVCacheConfig, "evictionStrategy">): number {
    const { numLayers, numKVHeads, maxSeqLen, headDim } = config;
    return numLayers * numKVHeads * maxSeqLen * headDim * 4 * 2; // f32, K+V
  }
}
