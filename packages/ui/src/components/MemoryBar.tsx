/**
 * MemoryBar — shows current backend, estimated weight size, and KV cache usage.
 * Displayed at the top of all app templates once a model is loaded.
 */

import React from "react";

interface MemoryInfo {
  backend: string;
  modelId: string;
  estimatedWeightsGB: string;
  kvCacheGB: string;
}

interface MemoryBarProps {
  info: MemoryInfo;
}

export function MemoryBar({ info }: MemoryBarProps) {
  const backendColor: Record<string, string> = {
    webgpu: "#6366f1",
    webgl: "#f59e0b",
    wasm: "#10b981",
    cpu: "#ef4444",
  };

  const color = backendColor[info.backend] ?? "#888";

  return (
    <div style={styles.bar}>
      <div style={styles.left}>
        <span style={{ ...styles.backendBadge, background: color }}>
          {info.backend.toUpperCase()}
        </span>
        <span style={styles.modelName}>
          {info.modelId.split("/").pop()}
        </span>
      </div>
      <div style={styles.right}>
        <Metric label="Weights" value={info.estimatedWeightsGB} />
        <Divider />
        <Metric label="KV Cache" value={info.kvCacheGB} />
      </div>
    </div>
  );
}

function Metric({ label, value }: { label: string; value: string }) {
  return (
    <div style={styles.metric}>
      <span style={styles.metricLabel}>{label}</span>
      <span style={styles.metricValue}>{value}</span>
    </div>
  );
}

function Divider() {
  return <div style={{ width: 1, height: 20, background: "#2a2a2a" }} />;
}

const styles: Record<string, React.CSSProperties> = {
  bar: {
    display: "flex",
    alignItems: "center",
    justifyContent: "space-between",
    background: "#141414",
    border: "1px solid #2a2a2a",
    borderRadius: 8,
    padding: "6px 12px",
    marginBottom: 12,
    fontSize: 12,
  },
  left: { display: "flex", alignItems: "center", gap: 8 },
  backendBadge: {
    padding: "2px 8px",
    borderRadius: 4,
    color: "#fff",
    fontWeight: 700,
    fontSize: 11,
    letterSpacing: "0.05em",
  },
  modelName: { color: "#888", fontFamily: "monospace" },
  right: { display: "flex", alignItems: "center", gap: 12 },
  metric: { display: "flex", flexDirection: "column", alignItems: "flex-end" },
  metricLabel: { color: "#555", fontSize: 10, textTransform: "uppercase", letterSpacing: "0.05em" },
  metricValue: { color: "#e0e0e0", fontWeight: 600, fontFamily: "monospace" },
};
