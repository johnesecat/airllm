/**
 * Core transformer inference engine.
 * Runs one forward pass per token using layer-by-layer streaming.
 * Supports LLaMA/Mistral architecture (GQA, SwiGLU, RoPE, RMSNorm).
 */

import type { ModelConfig, LayerWeights, GenerationConfig } from "../backend/types.js";
import { KVCacheManager } from "./kv-cache.js";
import { WASMBackend } from "../backend/wasm.js";

export class TransformerEngine {
  private config: ModelConfig;
  private kvCache: KVCacheManager;
  private ops: WASMBackend;

  // Persistent tensors (kept in memory across layers)
  private embeddings: Float32Array | null = null;
  private embeddingWeight: Float32Array | null = null;
  private lmHeadWeight: Float32Array | null = null;
  private finalNormWeight: Float32Array | null = null;

  constructor(config: ModelConfig) {
    this.config = config;
    this.ops = new WASMBackend();
    this.kvCache = new KVCacheManager({
      numLayers: config.numHiddenLayers,
      numKVHeads: config.numKeyValueHeads,
      headDim: config.hiddenSize / config.numAttentionHeads,
      maxSeqLen: Math.min(config.maxPositionEmbeddings, 2048),
      evictionStrategy: "sliding_window",
      windowSize: 2048,
    });
  }

  async initialize(): Promise<void> {
    await this.ops.initialize();
  }

  setEmbeddings(weight: Float32Array): void {
    this.embeddingWeight = weight;
  }

  setLMHead(weight: Float32Array): void {
    this.lmHeadWeight = weight;
  }

  setFinalNorm(weight: Float32Array): void {
    this.finalNormWeight = weight;
  }

  /** Embed input token IDs → hidden states */
  embed(tokenIds: number[]): Float32Array {
    if (!this.embeddingWeight) throw new Error("Embeddings not loaded");
    const { hiddenSize } = this.config;
    const seqLen = tokenIds.length;
    const hidden = new Float32Array(seqLen * hiddenSize);

    for (let i = 0; i < seqLen; i++) {
      const tokenId = tokenIds[i]!;
      const srcOffset = tokenId * hiddenSize;
      hidden.set(
        this.embeddingWeight.subarray(srcOffset, srcOffset + hiddenSize),
        i * hiddenSize,
      );
    }
    return hidden;
  }

  /**
   * Run one transformer layer on the hidden states.
   * Loads weights, runs attention + FFN, then the caller should free weights.
   */
  runLayer(
    hidden: Float32Array,
    weights: LayerWeights,
    seqLen: number,
    posOffset: number,
  ): Float32Array {
    const { hiddenSize, numAttentionHeads, numKeyValueHeads, rmsNormEps } = this.config;
    const headDim = hiddenSize / numAttentionHeads;

    // 1. Pre-attention RMSNorm
    const normed = new Float32Array(hidden.length);
    this.ops.rmsNorm(
      hidden,
      new Float32Array(weights.input_layernorm),
      normed,
      hiddenSize,
      rmsNormEps,
    );

    // 2. QKV projections
    const q = this.linearNoBias(normed, new Float32Array(weights.q_proj), seqLen, hiddenSize, hiddenSize);
    const k = this.linearNoBias(normed, new Float32Array(weights.k_proj), seqLen, hiddenSize, numKeyValueHeads * headDim);
    const v = this.linearNoBias(normed, new Float32Array(weights.v_proj), seqLen, hiddenSize, numKeyValueHeads * headDim);

    // 3. RoPE
    this.applyRoPE(q, seqLen, numAttentionHeads, headDim, posOffset);
    this.applyRoPE(k, seqLen, numKeyValueHeads, headDim, posOffset);

    // 4. Update KV cache
    this.kvCache.update(weights.layerIdx, k, v, seqLen);
    const { keys: cachedK, values: cachedV, seqLen: cacheLen } = this.kvCache.get(weights.layerIdx);

    // 5. Grouped Query Attention
    const attnOut = this.groupedQueryAttention(
      q, cachedK, cachedV,
      seqLen, cacheLen,
      numAttentionHeads, numKeyValueHeads, headDim,
    );

    // 6. Output projection
    const attnProj = this.linearNoBias(attnOut, new Float32Array(weights.o_proj), seqLen, hiddenSize, hiddenSize);

    // 7. Residual connection
    const afterAttn = new Float32Array(hidden.length);
    for (let i = 0; i < hidden.length; i++) {
      afterAttn[i] = hidden[i]! + attnProj[i]!;
    }

    // 8. Post-attention RMSNorm
    const normed2 = new Float32Array(afterAttn.length);
    this.ops.rmsNorm(
      afterAttn,
      new Float32Array(weights.post_attention_layernorm),
      normed2,
      hiddenSize,
      rmsNormEps,
    );

    // 9. SwiGLU FFN (LLaMA-style)
    const ffnOut = this.swiGLUFFN(normed2, weights, seqLen);

    // 10. Second residual
    const output = new Float32Array(afterAttn.length);
    for (let i = 0; i < afterAttn.length; i++) {
      output[i] = afterAttn[i]! + ffnOut[i]!;
    }

    return output;
  }

  /** Project hidden states to vocabulary logits */
  projectToVocab(hidden: Float32Array, seqLen: number): Float32Array {
    if (!this.lmHeadWeight || !this.finalNormWeight) {
      throw new Error("LM head or final norm not loaded");
    }
    const { hiddenSize, vocabSize } = this.config;

    // Final RMSNorm
    const normed = new Float32Array(hidden.length);
    this.ops.rmsNorm(hidden, this.finalNormWeight, normed, hiddenSize, this.config.rmsNormEps);

    // Only compute logits for the last token (autoregressive generation)
    const lastHidden = normed.subarray((seqLen - 1) * hiddenSize, seqLen * hiddenSize);
    return this.linearNoBias(lastHidden, this.lmHeadWeight, 1, hiddenSize, vocabSize);
  }

  /** Sample next token from logits */
  sample(logits: Float32Array, config: GenerationConfig): number {
    const { temperature = 1.0, topP = 0.9, topK = 50, doSample = true } = config;

    if (!doSample || temperature === 0) {
      // Greedy
      let maxIdx = 0;
      let maxVal = logits[0]!;
      for (let i = 1; i < logits.length; i++) {
        if (logits[i]! > maxVal) { maxVal = logits[i]!; maxIdx = i; }
      }
      return maxIdx;
    }

    // Temperature scaling + softmax
    const scaled = new Float32Array(logits.length);
    for (let i = 0; i < logits.length; i++) scaled[i] = logits[i]! / temperature;
    this.ops.softmax(scaled, 1.0);

    // Top-K filtering
    if (topK > 0 && topK < logits.length) {
      const sorted = Array.from(scaled)
        .map((v, i) => ({ v, i }))
        .sort((a, b) => b.v - a.v);
      for (let i = topK; i < sorted.length; i++) scaled[sorted[i]!.i] = 0;
    }

    // Top-P (nucleus) filtering
    if (topP < 1.0) {
      const sorted = Array.from(scaled)
        .map((v, i) => ({ v, i }))
        .sort((a, b) => b.v - a.v);
      let cumSum = 0;
      for (const { v, i } of sorted) {
        cumSum += v;
        if (cumSum > topP) scaled[i] = 0;
      }
    }

    // Renormalize and sample
    let sum = 0;
    for (let i = 0; i < scaled.length; i++) sum += scaled[i]!;
    const r = Math.random() * sum;
    let cumulative = 0;
    for (let i = 0; i < scaled.length; i++) {
      cumulative += scaled[i]!;
      if (cumulative >= r) return i;
    }
    return scaled.length - 1;
  }

  resetCache(): void {
    this.kvCache.clear();
  }

  // ─── Private helpers ───────────────────────────────────────────────────────

  private linearNoBias(
    input: Float32Array,
    weight: Float32Array,
    M: number, K: number, N: number,
  ): Float32Array {
    const out = new Float32Array(M * N);
    this.ops.matmul(input, weight, M, K, N, out);
    return out;
  }

  private applyRoPE(
    x: Float32Array,
    seqLen: number,
    numHeads: number,
    headDim: number,
    posOffset: number,
  ): void {
    const halfDim = headDim / 2;
    const base = this.config.ropeTheta;

    for (let h = 0; h < numHeads; h++) {
      for (let s = 0; s < seqLen; s++) {
        const pos = posOffset + s;
        const offset = h * seqLen * headDim + s * headDim;
        for (let i = 0; i < halfDim; i++) {
          const theta = pos / Math.pow(base, (2 * i) / headDim);
          const cos = Math.cos(theta);
          const sin = Math.sin(theta);
          const x0 = x[offset + i]!;
          const x1 = x[offset + i + halfDim]!;
          x[offset + i] = x0 * cos - x1 * sin;
          x[offset + i + halfDim] = x0 * sin + x1 * cos;
        }
      }
    }
  }

  private groupedQueryAttention(
    q: Float32Array, k: Float32Array, v: Float32Array,
    qSeqLen: number, kvSeqLen: number,
    numHeads: number, numKVHeads: number, headDim: number,
  ): Float32Array {
    const groupSize = numHeads / numKVHeads;
    const scale = 1 / Math.sqrt(headDim);
    const out = new Float32Array(qSeqLen * numHeads * headDim);

    for (let h = 0; h < numHeads; h++) {
      const kvH = Math.floor(h / groupSize);

      for (let qPos = 0; qPos < qSeqLen; qPos++) {
        const qOffset = h * qSeqLen * headDim + qPos * headDim;
        const scores = new Float32Array(kvSeqLen);

        // QK^T
        for (let kPos = 0; kPos < kvSeqLen; kPos++) {
          const kOffset = kvH * kvSeqLen * headDim + kPos * headDim;
          let dot = 0;
          for (let d = 0; d < headDim; d++) {
            dot += q[qOffset + d]! * k[kOffset + d]!;
          }
          // Causal mask: only attend to positions <= current
          scores[kPos] = kPos <= (kvSeqLen - qSeqLen + qPos) ? dot * scale : -1e9;
        }

        // Softmax
        this.ops.softmax(scores, 1.0);

        // Weighted sum of V
        const outOffset = h * qSeqLen * headDim + qPos * headDim;
        for (let kPos = 0; kPos < kvSeqLen; kPos++) {
          const vOffset = kvH * kvSeqLen * headDim + kPos * headDim;
          const w = scores[kPos]!;
          for (let d = 0; d < headDim; d++) {
            out[outOffset + d]! += w * v[vOffset + d]!;
          }
        }
      }
    }

    return out;
  }

  private swiGLUFFN(
    input: Float32Array,
    weights: LayerWeights,
    seqLen: number,
  ): Float32Array {
    const { hiddenSize, intermediateSize } = this.config;

    const gate = this.linearNoBias(
      input, new Float32Array(weights.gate_proj!), seqLen, hiddenSize, intermediateSize,
    );
    const up = this.linearNoBias(
      input, new Float32Array(weights.up_proj!), seqLen, hiddenSize, intermediateSize,
    );

    // SiLU(gate) * up
    const activated = new Float32Array(gate.length);
    this.ops.silu(gate, activated);
    for (let i = 0; i < activated.length; i++) activated[i]! *= up[i]!;

    return this.linearNoBias(
      activated, new Float32Array(weights.down_proj!), seqLen, intermediateSize, hiddenSize,
    );
  }
}
