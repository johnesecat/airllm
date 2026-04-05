/**
 * AirLLM Basic Chat — complete example app.
 *
 * Demonstrates:
 * - AutoModel.from_pretrained() with progress tracking
 * - Streaming token generation
 * - Layer-by-layer loading visualization
 * - Backend detection and display
 * - Mobile-responsive layout
 */

import React, { useState, useRef, useEffect, useCallback } from "react";
import { AutoModel, type AirLLMModel, type DownloadProgress } from "@airllm/runtime";
import { ModelLoader } from "./components/ModelLoader.tsx";
import { ChatMessage } from "./components/ChatMessage.tsx";
import { MemoryBar } from "./components/MemoryBar.tsx";
import { LayerViz } from "./components/LayerViz.tsx";
import { BackendStatus } from "./components/BackendStatus.tsx";

// ─── Configuration ────────────────────────────────────────────────────────────
// Change this to any HF model ID. Smaller models load faster.
// Recommended for 4GB VRAM: huihui-ai/Mistral-7B-v0.1-hf (INT4)
// For testing: HuggingFaceTB/SmolLM2-360M-Instruct (FP16, ~720MB)
const MODEL_ID = "HuggingFaceTB/SmolLM2-360M-Instruct";
const QUANTIZATION = "fp16" as const;

interface Message {
  role: "user" | "assistant";
  content: string;
  id: string;
}

type AppView = "chat" | "layers" | "backends";

export default function App() {
  const [model, setModel] = useState<AirLLMModel | null>(null);
  const [messages, setMessages] = useState<Message[]>([]);
  const [input, setInput] = useState("");
  const [generating, setGenerating] = useState(false);
  const [progress, setProgress] = useState<DownloadProgress | null>(null);
  const [activeLayer, setActiveLayer] = useState(-1);
  const [totalLayers, setTotalLayers] = useState(32);
  const [view, setView] = useState<AppView>("chat");
  const [streamingId, setStreamingId] = useState<string | null>(null);

  const messagesEndRef = useRef<HTMLDivElement>(null);
  const inputRef = useRef<HTMLInputElement>(null);
  const abortRef = useRef<AbortController | null>(null);

  // Auto-scroll to latest message
  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  const loadModel = useCallback(async () => {
    const m = await AutoModel.from_pretrained(MODEL_ID, {
      quantization: QUANTIZATION,
      lowMemory: true,
      cache: true,
      onProgress: setProgress,
      onLayerLoad: (layer, total) => {
        setActiveLayer(layer);
        setTotalLayers(total);
      },
    });
    setModel(m);
    setProgress(null);
    setActiveLayer(-1);
  }, []);

  const sendMessage = useCallback(async () => {
    if (!model || !input.trim() || generating) return;

    const userText = input.trim();
    setInput("");

    const userId = crypto.randomUUID();
    const assistantId = crypto.randomUUID();

    setMessages((prev) => [
      ...prev,
      { role: "user", content: userText, id: userId },
      { role: "assistant", content: "", id: assistantId },
    ]);
    setGenerating(true);
    setStreamingId(assistantId);

    abortRef.current = new AbortController();

    try {
      for await (const token of model.stream(userText, {
        maxNewTokens: 512,
        temperature: 0.7,
        topP: 0.9,
        onLayerLoad: (layer, total) => {
          setActiveLayer(layer);
          setTotalLayers(total);
        },
      })) {
        setMessages((prev) => {
          const next = [...prev];
          const last = next[next.length - 1];
          if (last && last.id === assistantId) {
            next[next.length - 1] = { ...last, content: last.content + token };
          }
          return next;
        });
      }
    } catch (e) {
      if (String(e).includes("aborted")) return;
      setMessages((prev) => {
        const next = [...prev];
        const last = next[next.length - 1];
        if (last && last.id === assistantId) {
          next[next.length - 1] = {
            ...last,
            content: last.content || `Error: ${String(e)}`,
          };
        }
        return next;
      });
    } finally {
      setGenerating(false);
      setStreamingId(null);
      setActiveLayer(-1);
      inputRef.current?.focus();
    }
  }, [model, input, generating]);

  const stopGeneration = useCallback(() => {
    abortRef.current?.abort();
    setGenerating(false);
    setStreamingId(null);
  }, []);

  const clearChat = useCallback(() => {
    setMessages([]);
    model?.dispose().then(() => setModel(null));
  }, [model]);

  return (
    <div style={styles.app}>
      {/* Header */}
      <header style={styles.header}>
        <div style={styles.headerLeft}>
          <span style={styles.logo}>⚡ AirLLM</span>
          <span style={styles.modelBadge}>{MODEL_ID.split("/").pop()}</span>
        </div>
        {model && (
          <nav style={styles.nav}>
            {(["chat", "layers", "backends"] as AppView[]).map((v) => (
              <button
                key={v}
                onClick={() => setView(v)}
                style={{ ...styles.navBtn, ...(view === v ? styles.navBtnActive : {}) }}
              >
                {v === "chat" ? "💬" : v === "layers" ? "🔲" : "⚙️"} {v}
              </button>
            ))}
            <button onClick={clearChat} style={styles.clearBtn} title="Clear chat and unload model">
              ✕
            </button>
          </nav>
        )}
      </header>

      {/* Main content */}
      <main style={styles.main}>
        {!model ? (
          <ModelLoader
            modelId={MODEL_ID}
            onLoad={loadModel}
            progress={progress}
          />
        ) : view === "layers" ? (
          <div style={styles.panel}>
            <MemoryBar info={model.memoryInfo()} />
            <LayerViz activeLayer={activeLayer} totalLayers={totalLayers} />
            <div style={styles.layerNote}>
              Each block represents one transformer layer. Purple = active, green = complete.
            </div>
          </div>
        ) : view === "backends" ? (
          <div style={styles.panel}>
            <MemoryBar info={model.memoryInfo()} />
            <BackendStatus />
          </div>
        ) : (
          /* Chat view */
          <div style={styles.chatContainer}>
            <MemoryBar info={model.memoryInfo()} />

            {/* Messages */}
            <div style={styles.messages}>
              {messages.length === 0 && (
                <div style={styles.emptyState}>
                  <div style={styles.emptyIcon}>🤖</div>
                  <div style={styles.emptyTitle}>Model loaded and ready</div>
                  <div style={styles.emptySubtitle}>
                    Running {MODEL_ID} in your browser via WebGPU
                  </div>
                  <div style={styles.suggestions}>
                    {[
                      "Explain quantum computing simply",
                      "Write a haiku about the ocean",
                      "What is the meaning of life?",
                    ].map((s) => (
                      <button
                        key={s}
                        onClick={() => { setInput(s); inputRef.current?.focus(); }}
                        style={styles.suggestion}
                      >
                        {s}
                      </button>
                    ))}
                  </div>
                </div>
              )}
              {messages.map((msg) => (
                <ChatMessage
                  key={msg.id}
                  message={msg}
                  isStreaming={msg.id === streamingId}
                />
              ))}
              <div ref={messagesEndRef} />
            </div>

            {/* Layer activity indicator during generation */}
            {generating && (
              <div style={styles.generatingBar}>
                <div style={styles.generatingDot} />
                <span style={styles.generatingText}>
                  {activeLayer > 0
                    ? `Layer ${activeLayer}/${totalLayers}`
                    : "Generating..."}
                </span>
              </div>
            )}

            {/* Input */}
            <div style={styles.inputRow}>
              <input
                ref={inputRef}
                value={input}
                onChange={(e) => setInput(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter" && !e.shiftKey) {
                    e.preventDefault();
                    sendMessage();
                  }
                }}
                placeholder="Message the AI..."
                disabled={generating}
                style={styles.input}
                autoComplete="off"
              />
              {generating ? (
                <button onClick={stopGeneration} style={styles.stopBtn}>
                  ⏹ Stop
                </button>
              ) : (
                <button
                  onClick={sendMessage}
                  disabled={!input.trim()}
                  style={{
                    ...styles.sendBtn,
                    opacity: input.trim() ? 1 : 0.4,
                    cursor: input.trim() ? "pointer" : "default",
                  }}
                >
                  Send ↑
                </button>
              )}
            </div>
          </div>
        )}
      </main>
    </div>
  );
}

const styles: Record<string, React.CSSProperties> = {
  app: {
    height: "100vh",
    display: "flex",
    flexDirection: "column",
    background: "#0a0a0a",
  },
  header: {
    display: "flex",
    alignItems: "center",
    justifyContent: "space-between",
    padding: "10px 16px",
    borderBottom: "1px solid #1a1a1a",
    background: "#0d0d0d",
    flexShrink: 0,
  },
  headerLeft: { display: "flex", alignItems: "center", gap: 10 },
  logo: { fontSize: 16, fontWeight: 800, color: "#fff", letterSpacing: "-0.02em" },
  modelBadge: {
    fontSize: 11,
    color: "#888",
    background: "#1a1a1a",
    border: "1px solid #2a2a2a",
    borderRadius: 4,
    padding: "2px 8px",
    fontFamily: "monospace",
  },
  nav: { display: "flex", alignItems: "center", gap: 4 },
  navBtn: {
    padding: "5px 10px",
    borderRadius: 6,
    border: "1px solid transparent",
    background: "transparent",
    color: "#888",
    fontSize: 12,
    cursor: "pointer",
    textTransform: "capitalize",
  },
  navBtnActive: {
    background: "#1a1a1a",
    border: "1px solid #2a2a2a",
    color: "#e0e0e0",
  },
  clearBtn: {
    padding: "5px 10px",
    borderRadius: 6,
    border: "1px solid #2a2a2a",
    background: "transparent",
    color: "#555",
    fontSize: 12,
    cursor: "pointer",
    marginLeft: 4,
  },
  main: {
    flex: 1,
    overflow: "hidden",
    display: "flex",
    flexDirection: "column",
  },
  panel: {
    padding: 16,
    display: "flex",
    flexDirection: "column",
    gap: 12,
    maxWidth: 700,
    margin: "0 auto",
    width: "100%",
  },
  layerNote: { fontSize: 12, color: "#555", textAlign: "center" },
  chatContainer: {
    flex: 1,
    display: "flex",
    flexDirection: "column",
    maxWidth: 800,
    margin: "0 auto",
    width: "100%",
    padding: "0 16px",
    overflow: "hidden",
  },
  messages: {
    flex: 1,
    overflowY: "auto",
    padding: "12px 0",
    display: "flex",
    flexDirection: "column",
  },
  emptyState: {
    flex: 1,
    display: "flex",
    flexDirection: "column",
    alignItems: "center",
    justifyContent: "center",
    padding: 32,
    gap: 8,
  },
  emptyIcon: { fontSize: 48, marginBottom: 8 },
  emptyTitle: { fontSize: 18, fontWeight: 700, color: "#e0e0e0" },
  emptySubtitle: { fontSize: 13, color: "#666", marginBottom: 16 },
  suggestions: { display: "flex", flexDirection: "column", gap: 8, width: "100%", maxWidth: 400 },
  suggestion: {
    padding: "10px 16px",
    borderRadius: 8,
    border: "1px solid #2a2a2a",
    background: "#141414",
    color: "#aaa",
    fontSize: 13,
    cursor: "pointer",
    textAlign: "left",
    transition: "border-color 0.2s, color 0.2s",
  },
  generatingBar: {
    display: "flex",
    alignItems: "center",
    gap: 8,
    padding: "6px 0",
    fontSize: 12,
    color: "#888",
  },
  generatingDot: {
    width: 6,
    height: 6,
    borderRadius: "50%",
    background: "#6366f1",
    animation: "blink 1s step-end infinite",
  },
  generatingText: { fontFamily: "monospace" },
  inputRow: {
    display: "flex",
    gap: 8,
    padding: "12px 0 16px",
    borderTop: "1px solid #1a1a1a",
  },
  input: {
    flex: 1,
    padding: "12px 16px",
    borderRadius: 10,
    border: "1px solid #2a2a2a",
    background: "#141414",
    color: "#e0e0e0",
    fontSize: 14,
    outline: "none",
    transition: "border-color 0.2s",
  },
  sendBtn: {
    padding: "12px 20px",
    borderRadius: 10,
    background: "#6366f1",
    color: "#fff",
    border: "none",
    fontSize: 14,
    fontWeight: 600,
    transition: "opacity 0.2s",
    flexShrink: 0,
  },
  stopBtn: {
    padding: "12px 20px",
    borderRadius: 10,
    background: "#2a2a2a",
    color: "#e0e0e0",
    border: "1px solid #3a3a3a",
    fontSize: 14,
    fontWeight: 600,
    cursor: "pointer",
    flexShrink: 0,
  },
};
