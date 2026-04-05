# AirLLM Basic Chat

A complete chat app running a large language model entirely in the browser using WebGPU.
No backend. No API keys. No server costs.

**[Live Demo →](https://your-username.github.io/airllm-basic-chat)**

## How it works

1. User opens the page in Chrome/Edge/Safari
2. Model weights stream from Hugging Face Hub, cached in IndexedDB
3. Each transformer layer loads → runs → unloads (layer-by-layer streaming)
4. Tokens stream back to the UI in real time
5. Everything runs on the user's GPU via WebGPU

## Quick start

```bash
npm install
npm run dev
# Open http://localhost:3000
```

## Change the model

Edit `src/App.tsx`:

```ts
const MODEL_ID = "huihui-ai/Mistral-7B-v0.1-hf";  // any HF model
const QUANTIZATION = "int4";                         // fp16 | int8 | int4
```

Or use the CLI to add a model:

```bash
npx ai-webgpu add-model huihui-ai/Mistral-7B-v0.1-hf --quantize int4
```

## Deploy to GitHub Pages

### Automatic (recommended)

Push to `main` — the included GitHub Actions workflow deploys automatically.

Enable Pages in your repo: **Settings → Pages → Source: gh-pages branch**

### Manual

```bash
npm run build
npx ai-webgpu deploy
```

## Browser requirements

| Browser | Version | WebGPU |
|---------|---------|--------|
| Chrome  | 113+    | ✓ Full |
| Edge    | 113+    | ✓ Full |
| Safari  | 17+     | ✓ macOS/iOS |
| Firefox | 118+    | ⚠️ Flag required |

## Model recommendations

| Model | Size (INT4) | VRAM needed | Speed |
|-------|-------------|-------------|-------|
| SmolLM2-360M | ~180 MB | <1 GB | Fast |
| Qwen2.5-1.5B | ~900 MB | ~1.5 GB | Good |
| Mistral-7B (INT4) | ~4 GB | ~4.5 GB | Moderate |
| Llama-3.1-8B (INT4) | ~4.5 GB | ~5 GB | Moderate |

## Architecture

```
Browser
  └── React UI
        └── @airllm/runtime
              ├── AutoModel.from_pretrained()
              ├── HF Hub streaming (fetch + IndexedDB cache)
              ├── Safetensors parser
              ├── Layer-by-layer loader
              ├── WebGPU inference engine
              │     ├── matmul.wgsl
              │     ├── attention.wgsl (GQA)
              │     ├── layernorm.wgsl (RMSNorm)
              │     └── activations.wgsl (SwiGLU, RoPE)
              └── Fallback: WebGL → WASM → CPU
```

## Generated with

```bash
npx ai-webgpu create-app my-chat --template chat --int4
```
