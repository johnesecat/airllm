# AirLLM — Browser-Native LLM Platform Architecture

## System Overview

AirLLM is a static-hosting-first platform for running large language models
entirely in the browser using WebGPU, with graceful fallback to WebGL/WASM/CPU.
No backend required. Deploy to GitHub Pages.

---

## Realistic Capability Matrix

| Model Size | VRAM Required | Quantization | Feasibility |
|------------|--------------|--------------|-------------|
| 1–3B       | ~1–2 GB      | FP16/INT8    | ✅ Works well |
| 7B         | ~3–4 GB      | INT4         | ✅ Feasible with streaming |
| 13B        | ~6–8 GB      | INT4         | ⚠️ Needs high-end GPU |
| 30B        | ~15 GB       | INT4         | ⚠️ Desktop only, slow |
| 70B+       | ~35 GB+      | INT4         | ❌ Not practical in browser |

**Honest assessment**: 70B–405B models cannot run in a browser on consumer
hardware. The platform is architected to handle them gracefully (streaming,
chunking, partial inference) but will redirect users to smaller quantized
variants automatically.

---

## Architecture Layers

```
┌─────────────────────────────────────────────────────────┐
│                    User Application                      │
│              (Chat UI / Playground / Demo)               │
└─────────────────────────┬───────────────────────────────┘
                          │ AutoModel API
┌─────────────────────────▼───────────────────────────────┐
│                   AirLLM Runtime                         │
│  ┌─────────────┐  ┌──────────────┐  ┌────────────────┐  │
│  │ Model Loader│  │  Tokenizer   │  │  KV Cache Mgr  │  │
│  │  (Streaming)│  │  (HF format) │  │  (Compressed)  │  │
│  └──────┬──────┘  └──────┬───────┘  └───────┬────────┘  │
│         │                │                   │           │
│  ┌──────▼──────────────────────────────────▼─────────┐  │
│  │              Inference Engine                       │  │
│  │  ┌──────────┐  ┌──────────┐  ┌──────────────────┐  │  │
│  │  │ Attention│  │   FFN    │  │  Layer Scheduler  │  │  │
│  │  │  (MHA/GQA│  │ (SwiGLU) │  │  (Load/Run/Free) │  │  │
│  │  └──────────┘  └──────────┘  └──────────────────┘  │  │
│  └─────────────────────────────────────────────────────┘  │
└─────────────────────────┬───────────────────────────────┘
                          │
┌─────────────────────────▼───────────────────────────────┐
│                  Backend Abstraction                      │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌─────────┐  │
│  │  WebGPU  │→ │  WebGL2  │→ │   WASM   │→ │  CPU JS │  │
│  │ (Primary)│  │(Fallback)│  │(Fallback)│  │(Last)   │  │
│  └──────────┘  └──────────┘  └──────────┘  └─────────┘  │
└─────────────────────────┬───────────────────────────────┘
                          │
┌─────────────────────────▼───────────────────────────────┐
│                  Storage Layer                            │
│  ┌──────────────────┐  ┌──────────────────────────────┐  │
│  │    IndexedDB     │  │   Hugging Face Hub / CDN     │  │
│  │  (Shard Cache)   │  │   (Streaming safetensors)    │  │
│  └──────────────────┘  └──────────────────────────────┘  │
└─────────────────────────────────────────────────────────┘
```

---

## API Contract

### AutoModel API

```typescript
// Load a model (streams weights layer-by-layer)
const model = await AutoModel.from_pretrained("huihui-ai/Mistral-7B-v0.1-hf", {
  quantization: "int4",     // "fp16" | "int8" | "int4"
  device: "auto",           // "webgpu" | "webgl" | "wasm" | "cpu" | "auto"
  lowMemory: true,          // Enable layer-by-layer streaming
  cache: true,              // Use IndexedDB cache
  onProgress: (p) => {},    // Progress callback
  onLayerLoad: (l) => {},   // Per-layer callback
});

// Text generation
const output = await model.generate("Hello, world!", {
  maxTokens: 256,
  temperature: 0.7,
  topP: 0.9,
  stream: true,             // AsyncGenerator<string>
  onToken: (tok) => {},     // Per-token callback
});

// Streaming generation
for await (const token of model.stream("Tell me a story")) {
  process.stdout.write(token);
}

// Memory info
const info = model.memoryInfo();
// { loaded: "2.1 GB", peak: "3.4 GB", backend: "webgpu" }

// Cleanup
await model.dispose();
```

### Model Loader Interface

```typescript
interface ModelLoader {
  loadConfig(modelId: string): Promise<ModelConfig>;
  loadTokenizer(modelId: string): Promise<Tokenizer>;
  streamLayer(modelId: string, layerIdx: number): AsyncGenerator<LayerShard>;
  cacheLayer(layerIdx: number, data: ArrayBuffer): Promise<void>;
  getCachedLayer(layerIdx: number): Promise<ArrayBuffer | null>;
  getDownloadProgress(): DownloadProgress;
}
```

### Runtime Execution Pipeline

```
Input Text
    │
    ▼
Tokenizer.encode()
    │
    ▼
Embedding Layer (load → run → keep in VRAM)
    │
    ▼
For each Transformer Layer (0..N):
    ├── Check IndexedDB cache
    ├── Stream shard from HF if not cached
    ├── Dequantize weights on GPU
    ├── Run Attention (MHA or GQA)
    ├── Run FFN (SwiGLU/GELU)
    ├── Update KV Cache
    └── Unload weights from VRAM
    │
    ▼
LM Head (load → run → unload)
    │
    ▼
Softmax + Sampling
    │
    ▼
Tokenizer.decode() → Token string
```

---

## CLI Command Structure

```
ai-webgpu <command> [options]

Commands:
  init [dir]                    Initialize a new AirLLM project
  create-app <name>             Create a new app from template
  add-model <hf-id>             Add a Hugging Face model to project
  build                         Build for production
  deploy                        Deploy to GitHub Pages
  dev                           Start development server
  model-info <hf-id>            Show model info and compatibility
  cache clear                   Clear local model cache

Options for create-app:
  --template <name>             chat | playground | streaming-demo
  --int4                        Use INT4 quantization (default for large models)
  --int8                        Use INT8 quantization
  --fp16                        Use FP16 (default for small models)
  --low-mem                     Enable aggressive memory optimization
  --mobile                      Optimize for mobile (smaller batch, less cache)

Options for add-model:
  --quantize <level>            Force quantization level
  --alias <name>                Local alias for the model

Options for build:
  --base-url <url>              Base URL for GitHub Pages
  --analyze                     Show bundle analysis
```

---

## Phased Execution Plan

### Phase 1: Minimal Working Runtime
**Goal**: Run a small model (GPT-2 / TinyLlama) end-to-end in browser
**Deliverables**: WebGPU tensor ops, tokenizer, basic attention, greedy decode
**Risks**: WebGPU API differences across browsers

### Phase 2: Streaming + Layer Loading
**Goal**: Load 7B model without OOM via layer-by-layer streaming
**Deliverables**: HF Hub streaming, IndexedDB cache, layer scheduler
**Risks**: HF CORS policies, safetensors parsing complexity

### Phase 3: Quantization
**Goal**: Run 7B in 4GB VRAM via INT4
**Deliverables**: INT4/INT8 dequantization shaders, GPTQ/AWQ support
**Risks**: Accuracy degradation, shader compilation time

### Phase 4: CLI Scaffolding
**Goal**: `npx ai-webgpu create-app my-chat --int4` works end-to-end
**Deliverables**: Full CLI, project templates, GitHub Actions
**Risks**: Cross-platform path handling

### Phase 5: UI + Visualization
**Goal**: Real-time layer loading visualization, token streaming
**Deliverables**: React UI components, progress indicators
**Risks**: UI blocking inference thread (use Web Workers)

### Phase 6: Performance Optimization
**Goal**: Maximize tokens/sec on target hardware
**Deliverables**: Operator fusion, KV cache compression, prefetching
**Risks**: Diminishing returns on browser-constrained GPU

### Phase 7: Large Model Handling
**Goal**: Graceful handling of 13B–30B models
**Deliverables**: Automatic model recommendation, partial offload
**Risks**: Practical limits of browser memory management
