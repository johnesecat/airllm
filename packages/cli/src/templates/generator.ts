import path from "node:path";
import fs from "fs-extra";

export interface ProjectOptions {
  name: string;
  targetDir: string;
  template: "chat" | "playground" | "streaming-demo";
  quantization: "fp16" | "int8" | "int4";
  lowMemory: boolean;
  mobile: boolean;
  modelId?: string;
}

export async function generateProject(opts: ProjectOptions): Promise<void> {
  await fs.ensureDir(opts.targetDir);

  // Write all files in parallel
  await Promise.all([
    writePackageJson(opts),
    writeViteConfig(opts),
    writeIndexHtml(opts),
    writeAirLLMConfig(opts),
    writeGitHubActions(opts),
    writeGitIgnore(opts),
    writeReadme(opts),
    writeAppSource(opts),
  ]);
}

async function writePackageJson(opts: ProjectOptions): Promise<void> {
  const pkg = {
    name: opts.name,
    version: "0.1.0",
    private: true,
    type: "module",
    scripts: {
      dev: "vite",
      build: "vite build",
      preview: "vite preview",
    },
    dependencies: {
      "@airllm/runtime": "^0.1.0",
      react: "^18.2.0",
      "react-dom": "^18.2.0",
    },
    devDependencies: {
      "@types/react": "^18.2.0",
      "@types/react-dom": "^18.2.0",
      "@vitejs/plugin-react": "^4.2.0",
      typescript: "^5.3.0",
      vite: "^5.0.0",
    },
  };
  await fs.writeJson(path.join(opts.targetDir, "package.json"), pkg, { spaces: 2 });
}

async function writeViteConfig(opts: ProjectOptions): Promise<void> {
  const content = `import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig({
  plugins: [react()],
  base: process.env.VITE_BASE_URL ?? "/",
  build: {
    target: "es2022",
    outDir: "dist",
  },
  optimizeDeps: {
    exclude: ["@airllm/runtime"],
  },
  server: {
    headers: {
      // Required for SharedArrayBuffer (used by WASM backend)
      "Cross-Origin-Opener-Policy": "same-origin",
      "Cross-Origin-Embedder-Policy": "require-corp",
    },
  },
});
`;
  await fs.writeFile(path.join(opts.targetDir, "vite.config.ts"), content);
}

async function writeIndexHtml(opts: ProjectOptions): Promise<void> {
  const content = `<!DOCTYPE html>
<html lang="en">
  <head>
    <meta charset="UTF-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1.0" />
    <title>${opts.name}</title>
    <meta name="description" content="AI-powered app running entirely in your browser" />
  </head>
  <body>
    <div id="root"></div>
    <script type="module" src="/src/main.tsx"></script>
  </body>
</html>
`;
  await fs.writeFile(path.join(opts.targetDir, "index.html"), content);
}

async function writeAirLLMConfig(opts: ProjectOptions): Promise<void> {
  const config = {
    name: opts.name,
    template: opts.template,
    quantization: opts.quantization,
    lowMemory: opts.lowMemory,
    mobile: opts.mobile,
    models: opts.modelId
      ? {
          default: {
            hfId: opts.modelId,
            quantization: opts.quantization,
          },
        }
      : {},
    createdAt: new Date().toISOString(),
  };
  await fs.writeJson(
    path.join(opts.targetDir, "airllm.config.json"),
    config,
    { spaces: 2 },
  );
}

async function writeGitIgnore(opts: ProjectOptions): Promise<void> {
  const content = `node_modules/
dist/
.env
.env.local
*.log
.DS_Store
`;
  await fs.writeFile(path.join(opts.targetDir, ".gitignore"), content);
}

async function writeGitHubActions(opts: ProjectOptions): Promise<void> {
  const workflowDir = path.join(opts.targetDir, ".github", "workflows");
  await fs.ensureDir(workflowDir);

  const workflow = `name: Deploy to GitHub Pages

on:
  push:
    branches: [main]
  workflow_dispatch:

permissions:
  contents: write
  pages: write
  id-token: write

jobs:
  deploy:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4

      - uses: actions/setup-node@v4
        with:
          node-version: "20"
          cache: "npm"

      - run: npm ci

      - name: Build
        run: npm run build
        env:
          VITE_BASE_URL: /\${{ github.event.repository.name }}/

      - name: Deploy to GitHub Pages
        uses: peaceiris/actions-gh-pages@v3
        with:
          github_token: \${{ secrets.GITHUB_TOKEN }}
          publish_dir: ./dist
          force_orphan: true
`;
  await fs.writeFile(path.join(workflowDir, "deploy.yml"), workflow);
}

async function writeReadme(opts: ProjectOptions): Promise<void> {
  const modelLine = opts.modelId
    ? `\`\`\`js\nconst model = await AutoModel.from_pretrained("${opts.modelId}");\n\`\`\``
    : `\`\`\`js\nconst model = await AutoModel.from_pretrained("huihui-ai/Mistral-7B-v0.1-hf", {\n  quantization: "int4",\n});\n\`\`\``;

  const content = `# ${opts.name}

Browser-native AI app powered by [AirLLM](https://github.com/airllm/airllm).
Runs large language models directly in the browser using WebGPU — no backend required.

## Quick start

\`\`\`bash
npm install
npm run dev
\`\`\`

## Add a model

\`\`\`bash
npx ai-webgpu add-model huihui-ai/Mistral-7B-v0.1-hf --quantize int4
\`\`\`

## Usage in code

${modelLine}

## Deploy

Push to \`main\` — GitHub Actions deploys automatically to GitHub Pages.

Or manually:

\`\`\`bash
npm run build
npx ai-webgpu deploy
\`\`\`

## Browser requirements

| Browser | Min version | Notes |
|---------|-------------|-------|
| Chrome/Edge | 113+ | Full WebGPU support |
| Firefox | 118+ | WebGPU behind flag |
| Safari | 17+ | WebGPU on macOS/iOS |

## Template: ${opts.template}

Generated with \`ai-webgpu create-app ${opts.name} --template ${opts.template} --${opts.quantization}\`
`;
  await fs.writeFile(path.join(opts.targetDir, "README.md"), content);
}

async function writeAppSource(opts: ProjectOptions): Promise<void> {
  const srcDir = path.join(opts.targetDir, "src");
  await fs.ensureDir(srcDir);

  // main.tsx
  await fs.writeFile(
    path.join(srcDir, "main.tsx"),
    `import React from "react";
import ReactDOM from "react-dom/client";
import App from "./App.tsx";
import "./index.css";

ReactDOM.createRoot(document.getElementById("root")!).render(
  <React.StrictMode>
    <App />
  </React.StrictMode>,
);
`,
  );

  // index.css
  await fs.writeFile(
    path.join(srcDir, "index.css"),
    `*, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }
body { font-family: system-ui, sans-serif; background: #0f0f0f; color: #e0e0e0; }
`,
  );

  // App.tsx — delegate to template
  const appContent = getAppTemplate(opts);
  await fs.writeFile(path.join(srcDir, "App.tsx"), appContent);
}

function getAppTemplate(opts: ProjectOptions): string {
  const modelId = opts.modelId ?? "huihui-ai/Mistral-7B-v0.1-hf";

  switch (opts.template) {
    case "chat":
      return getChatTemplate(modelId, opts.quantization);
    case "playground":
      return getPlaygroundTemplate(modelId, opts.quantization);
    case "streaming-demo":
      return getStreamingDemoTemplate(modelId, opts.quantization);
  }
}

function getChatTemplate(modelId: string, quant: string): string {
  return `import { useState, useRef, useEffect } from "react";
import { AutoModel, type AirLLMModel, type DownloadProgress } from "@airllm/runtime";
import { ModelLoader } from "./components/ModelLoader.tsx";
import { ChatMessage } from "./components/ChatMessage.tsx";
import { MemoryBar } from "./components/MemoryBar.tsx";

interface Message { role: "user" | "assistant"; content: string; }

export default function App() {
  const [model, setModel] = useState<AirLLMModel | null>(null);
  const [messages, setMessages] = useState<Message[]>([]);
  const [input, setInput] = useState("");
  const [generating, setGenerating] = useState(false);
  const [progress, setProgress] = useState<DownloadProgress | null>(null);
  const abortRef = useRef<AbortController | null>(null);

  async function loadModel() {
    const m = await AutoModel.from_pretrained("${modelId}", {
      quantization: "${quant}",
      onProgress: setProgress,
    });
    setModel(m);
    setProgress(null);
  }

  async function send() {
    if (!model || !input.trim() || generating) return;
    const userMsg = input.trim();
    setInput("");
    setMessages(prev => [...prev, { role: "user", content: userMsg }]);
    setGenerating(true);

    const assistantMsg: Message = { role: "assistant", content: "" };
    setMessages(prev => [...prev, assistantMsg]);

    abortRef.current = new AbortController();
    try {
      for await (const token of model.stream(userMsg, { maxNewTokens: 512 })) {
        setMessages(prev => {
          const next = [...prev];
          next[next.length - 1] = { role: "assistant", content: next[next.length - 1]!.content + token };
          return next;
        });
      }
    } finally {
      setGenerating(false);
    }
  }

  return (
    <div style={{ maxWidth: 800, margin: "0 auto", padding: 16, height: "100vh", display: "flex", flexDirection: "column" }}>
      <h1 style={{ fontSize: 20, fontWeight: 700, marginBottom: 8 }}>AirLLM Chat</h1>
      {model && <MemoryBar info={model.memoryInfo()} />}
      {!model ? (
        <ModelLoader onLoad={loadModel} progress={progress} modelId="${modelId}" />
      ) : (
        <>
          <div style={{ flex: 1, overflowY: "auto", padding: "8px 0" }}>
            {messages.map((m, i) => <ChatMessage key={i} message={m} />)}
          </div>
          <div style={{ display: "flex", gap: 8, marginTop: 8 }}>
            <input
              value={input}
              onChange={e => setInput(e.target.value)}
              onKeyDown={e => e.key === "Enter" && !e.shiftKey && send()}
              placeholder="Type a message..."
              disabled={generating}
              style={{ flex: 1, padding: "10px 14px", borderRadius: 8, border: "1px solid #333", background: "#1a1a1a", color: "#e0e0e0", fontSize: 14 }}
            />
            <button onClick={send} disabled={generating || !input.trim()}
              style={{ padding: "10px 20px", borderRadius: 8, background: "#6366f1", color: "#fff", border: "none", cursor: "pointer", fontWeight: 600 }}>
              {generating ? "..." : "Send"}
            </button>
          </div>
        </>
      )}
    </div>
  );
}
`;
}

function getPlaygroundTemplate(modelId: string, quant: string): string {
  return `import { useState } from "react";
import { AutoModel, type AirLLMModel, type DownloadProgress } from "@airllm/runtime";
import { ModelLoader } from "./components/ModelLoader.tsx";
import { MemoryBar } from "./components/MemoryBar.tsx";

export default function App() {
  const [model, setModel] = useState<AirLLMModel | null>(null);
  const [prompt, setPrompt] = useState("Once upon a time,");
  const [output, setOutput] = useState("");
  const [generating, setGenerating] = useState(false);
  const [progress, setProgress] = useState<DownloadProgress | null>(null);
  const [temperature, setTemperature] = useState(0.7);
  const [maxTokens, setMaxTokens] = useState(256);

  async function loadModel() {
    const m = await AutoModel.from_pretrained("${modelId}", {
      quantization: "${quant}",
      onProgress: setProgress,
    });
    setModel(m);
    setProgress(null);
  }

  async function generate() {
    if (!model || generating) return;
    setOutput("");
    setGenerating(true);
    try {
      for await (const token of model.stream(prompt, { maxNewTokens: maxTokens, temperature })) {
        setOutput(prev => prev + token);
      }
    } finally {
      setGenerating(false);
    }
  }

  return (
    <div style={{ maxWidth: 900, margin: "0 auto", padding: 24 }}>
      <h1 style={{ fontSize: 24, fontWeight: 700, marginBottom: 4 }}>Text Playground</h1>
      <p style={{ color: "#888", marginBottom: 16 }}>Run ${modelId} in your browser</p>
      {model && <MemoryBar info={model.memoryInfo()} />}
      {!model ? (
        <ModelLoader onLoad={loadModel} progress={progress} modelId="${modelId}" />
      ) : (
        <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 16 }}>
          <div>
            <label style={{ display: "block", marginBottom: 4, fontSize: 13, color: "#aaa" }}>Prompt</label>
            <textarea value={prompt} onChange={e => setPrompt(e.target.value)} rows={8}
              style={{ width: "100%", padding: 12, borderRadius: 8, border: "1px solid #333", background: "#1a1a1a", color: "#e0e0e0", fontSize: 14, resize: "vertical" }} />
            <div style={{ display: "flex", gap: 16, marginTop: 8 }}>
              <label style={{ fontSize: 13 }}>Temp: <input type="range" min={0} max={2} step={0.1} value={temperature} onChange={e => setTemperature(+e.target.value)} /> {temperature}</label>
              <label style={{ fontSize: 13 }}>Max tokens: <input type="number" value={maxTokens} onChange={e => setMaxTokens(+e.target.value)} style={{ width: 60, background: "#1a1a1a", color: "#e0e0e0", border: "1px solid #333", borderRadius: 4, padding: "2px 6px" }} /></label>
            </div>
            <button onClick={generate} disabled={generating}
              style={{ marginTop: 12, padding: "10px 24px", borderRadius: 8, background: "#6366f1", color: "#fff", border: "none", cursor: "pointer", fontWeight: 600, width: "100%" }}>
              {generating ? "Generating..." : "Generate"}
            </button>
          </div>
          <div>
            <label style={{ display: "block", marginBottom: 4, fontSize: 13, color: "#aaa" }}>Output</label>
            <div style={{ padding: 12, borderRadius: 8, border: "1px solid #333", background: "#1a1a1a", minHeight: 200, fontSize: 14, lineHeight: 1.6, whiteSpace: "pre-wrap" }}>
              {output || <span style={{ color: "#555" }}>Output will appear here...</span>}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
`;
}

function getStreamingDemoTemplate(modelId: string, quant: string): string {
  return `import { useState } from "react";
import { AutoModel, type AirLLMModel, type DownloadProgress } from "@airllm/runtime";
import { ModelLoader } from "./components/ModelLoader.tsx";
import { LayerViz } from "./components/LayerViz.tsx";
import { MemoryBar } from "./components/MemoryBar.tsx";

export default function App() {
  const [model, setModel] = useState<AirLLMModel | null>(null);
  const [output, setOutput] = useState("");
  const [generating, setGenerating] = useState(false);
  const [progress, setProgress] = useState<DownloadProgress | null>(null);
  const [activeLayer, setActiveLayer] = useState(-1);
  const [totalLayers, setTotalLayers] = useState(0);

  async function loadModel() {
    const m = await AutoModel.from_pretrained("${modelId}", {
      quantization: "${quant}",
      onProgress: setProgress,
      onLayerLoad: (l, total) => { setActiveLayer(l); setTotalLayers(total); },
    });
    setModel(m);
    setProgress(null);
    setTotalLayers(m.memoryInfo ? 0 : 0);
  }

  async function runDemo() {
    if (!model || generating) return;
    setOutput("");
    setGenerating(true);
    setActiveLayer(0);
    try {
      for await (const token of model.stream(
        "Explain how transformers work in simple terms:",
        {
          maxNewTokens: 300,
          onLayerLoad: (l, total) => { setActiveLayer(l); setTotalLayers(total); },
        }
      )) {
        setOutput(prev => prev + token);
      }
    } finally {
      setGenerating(false);
      setActiveLayer(-1);
    }
  }

  return (
    <div style={{ maxWidth: 1100, margin: "0 auto", padding: 24 }}>
      <h1 style={{ fontSize: 24, fontWeight: 700, marginBottom: 4 }}>Layer Streaming Demo</h1>
      <p style={{ color: "#888", marginBottom: 16 }}>Watch ${modelId} load and run layer-by-layer</p>
      {model && <MemoryBar info={model.memoryInfo()} />}
      {!model ? (
        <ModelLoader onLoad={loadModel} progress={progress} modelId="${modelId}" />
      ) : (
        <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 24 }}>
          <div>
            <LayerViz activeLayer={activeLayer} totalLayers={totalLayers || 32} />
            <button onClick={runDemo} disabled={generating}
              style={{ marginTop: 16, padding: "12px 32px", borderRadius: 8, background: "#6366f1", color: "#fff", border: "none", cursor: "pointer", fontWeight: 600, width: "100%" }}>
              {generating ? "Running..." : "Run Demo"}
            </button>
          </div>
          <div>
            <div style={{ padding: 16, borderRadius: 8, border: "1px solid #333", background: "#1a1a1a", minHeight: 300, fontSize: 14, lineHeight: 1.7, whiteSpace: "pre-wrap" }}>
              {output || <span style={{ color: "#555" }}>Click "Run Demo" to start...</span>}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
`;
}
