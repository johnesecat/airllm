/** Shared types for all compute backends */

export type BackendName = "webgpu" | "webgl" | "wasm" | "cpu";

export interface TensorDescriptor {
  shape: number[];
  dtype: "f32" | "f16" | "i32" | "u32" | "i4";
}

export interface ComputePass {
  shader: string;
  entryPoint: string;
  bindings: unknown[];
  workgroups: [number, number, number];
}

export interface Backend {
  readonly name: BackendName;
  initialize(): Promise<void>;
  memoryInfo(): { allocated: number; peak: number; unit: string };
}

export interface ModelConfig {
  architectureType: ArchitectureType;
  vocabSize: number;
  hiddenSize: number;
  intermediateSize: number;
  numHiddenLayers: number;
  numAttentionHeads: number;
  numKeyValueHeads: number;  // GQA: < numAttentionHeads; MHA: = numAttentionHeads
  maxPositionEmbeddings: number;
  rmsNormEps: number;
  ropeTheta: number;
  tieWordEmbeddings: boolean;
  torchDtype: "float16" | "bfloat16" | "float32";
  // Tokenizer
  bosTokenId: number;
  eosTokenId: number | number[];
  // Quantization (set after loading)
  quantization?: QuantizationConfig;
}

export type ArchitectureType =
  | "llama"      // LLaMA 1/2/3, Mistral, Qwen2, DeepSeek
  | "gpt2"       // GPT-2
  | "falcon"     // Falcon
  | "phi"        // Phi-2/3
  | "gemma"      // Gemma
  | "unknown";

export interface QuantizationConfig {
  method: "none" | "fp16" | "int8" | "int4";
  groupSize?: number;   // for INT4/INT8 group quantization
  bits?: number;
}

export interface LayerWeights {
  layerIdx: number;
  // Attention
  q_proj: ArrayBuffer;
  k_proj: ArrayBuffer;
  v_proj: ArrayBuffer;
  o_proj: ArrayBuffer;
  // FFN (LLaMA-style SwiGLU)
  gate_proj?: ArrayBuffer;
  up_proj?: ArrayBuffer;
  down_proj?: ArrayBuffer;
  // FFN (GPT-2 style)
  fc1?: ArrayBuffer;
  fc2?: ArrayBuffer;
  // Norms
  input_layernorm: ArrayBuffer;
  post_attention_layernorm: ArrayBuffer;
  // Quantization scales/zeros (if quantized)
  scales?: Record<string, ArrayBuffer>;
  zeros?: Record<string, ArrayBuffer>;
}

export interface GenerationConfig {
  maxNewTokens?: number;
  temperature?: number;
  topP?: number;
  topK?: number;
  repetitionPenalty?: number;
  doSample?: boolean;
  stream?: boolean;
  onToken?: ((token: string, tokenId: number) => void) | undefined;
  onLayerLoad?: ((layerIdx: number, total: number) => void) | undefined;
}

export interface DownloadProgress {
  modelId: string;
  totalBytes: number;
  downloadedBytes: number;
  cachedBytes: number;
  currentShard: string;
  layersLoaded: number;
  totalLayers: number;
  speedBytesPerSec: number;
  etaSeconds: number;
}
