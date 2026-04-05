/**
 * ModelLoader — shows download progress and a load button.
 * Displays per-shard progress, speed, ETA, and memory estimate.
 */

import React, { useState } from "react";
import type { DownloadProgress } from "@airllm/runtime";

interface ModelLoaderProps {
  modelId: string;
  onLoad: () => Promise<void>;
  progress: DownloadProgress | null;
}

export function ModelLoader({ modelId, onLoad, progress }: ModelLoaderProps) {
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function handleLoad() {
    setLoading(true);
    setError(null);
    try {
      await onLoad();
    } catch (e) {
      setError(String(e));
      setLoading(false);
    }
  }

  const pct = progress
    ? Math.round((progress.downloadedBytes / Math.max(progress.totalBytes, 1)) * 100)
    : 0;

  const speedStr = progress
    ? progress.speedBytesPerSec > 1e6
      ? `${(progress.speedBytesPerSec / 1e6).toFixed(1)} MB/s`
      : `${(progress.speedBytesPerSec / 1e3).toFixed(0)} KB/s`
    : "";

  const etaStr = progress && progress.etaSeconds < Infinity
    ? progress.etaSeconds < 60
      ? `${Math.round(progress.etaSeconds)}s`
      : `${Math.round(progress.etaSeconds / 60)}m`
    : "";

  return (
    <div style={styles.container}>
      <div style={styles.card}>
        {/* Header */}
        <div style={styles.header}>
          <div style={styles.icon}>🧠</div>
          <div>
            <div style={styles.title}>Load Model</div>
            <div style={styles.modelId}>{modelId}</div>
          </div>
        </div>

        {/* Info badges */}
        <div style={styles.badges}>
          <Badge label="WebGPU" color="#6366f1" />
          <Badge label="No backend" color="#10b981" />
          <Badge label="Runs in browser" color="#f59e0b" />
        </div>

        {/* Progress */}
        {loading && (
          <div style={styles.progressSection}>
            <div style={styles.progressHeader}>
              <span style={styles.progressLabel}>
                {progress ? `Downloading ${progress.currentShard}` : "Initializing..."}
              </span>
              <span style={styles.progressPct}>{pct}%</span>
            </div>
            <div style={styles.progressTrack}>
              <div
                style={{
                  ...styles.progressFill,
                  width: `${pct}%`,
                  background: pct === 100 ? "#10b981" : "#6366f1",
                }}
              />
            </div>
            {progress && (
              <div style={styles.progressMeta}>
                <span>{formatBytes(progress.downloadedBytes)} / {formatBytes(progress.totalBytes)}</span>
                <span>{speedStr} {etaStr && `· ETA ${etaStr}`}</span>
              </div>
            )}
            {progress && progress.cachedBytes > 0 && (
              <div style={styles.cacheNote}>
                ✓ {formatBytes(progress.cachedBytes)} loaded from cache
              </div>
            )}
          </div>
        )}

        {/* Error */}
        {error && (
          <div style={styles.error}>
            <strong>Error:</strong> {error}
          </div>
        )}

        {/* Load button */}
        {!loading && (
          <button onClick={handleLoad} style={styles.button}>
            Load Model
          </button>
        )}

        {/* Notes */}
        <div style={styles.notes}>
          <p>Model weights are downloaded once and cached in your browser.</p>
          <p>Requires WebGPU (Chrome 113+, Edge 113+, Safari 17+).</p>
        </div>
      </div>
    </div>
  );
}

function Badge({ label, color }: { label: string; color: string }) {
  return (
    <span style={{ ...styles.badge, borderColor: color, color }}>
      {label}
    </span>
  );
}

function formatBytes(bytes: number): string {
  if (bytes < 1024 ** 2) return `${(bytes / 1024).toFixed(0)} KB`;
  if (bytes < 1024 ** 3) return `${(bytes / 1024 ** 2).toFixed(1)} MB`;
  return `${(bytes / 1024 ** 3).toFixed(2)} GB`;
}

const styles: Record<string, React.CSSProperties> = {
  container: {
    display: "flex",
    alignItems: "center",
    justifyContent: "center",
    flex: 1,
    padding: 24,
  },
  card: {
    background: "#1a1a1a",
    border: "1px solid #2a2a2a",
    borderRadius: 16,
    padding: 32,
    maxWidth: 480,
    width: "100%",
  },
  header: {
    display: "flex",
    alignItems: "center",
    gap: 16,
    marginBottom: 20,
  },
  icon: { fontSize: 40 },
  title: { fontSize: 20, fontWeight: 700, color: "#fff" },
  modelId: { fontSize: 13, color: "#888", fontFamily: "monospace", marginTop: 2 },
  badges: { display: "flex", gap: 8, flexWrap: "wrap", marginBottom: 24 },
  badge: {
    fontSize: 12,
    padding: "3px 10px",
    borderRadius: 20,
    border: "1px solid",
    fontWeight: 500,
  },
  progressSection: { marginBottom: 20 },
  progressHeader: {
    display: "flex",
    justifyContent: "space-between",
    marginBottom: 6,
    fontSize: 13,
    color: "#aaa",
  },
  progressLabel: { overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap", maxWidth: "70%" },
  progressPct: { fontWeight: 700, color: "#fff" },
  progressTrack: {
    height: 8,
    background: "#2a2a2a",
    borderRadius: 4,
    overflow: "hidden",
  },
  progressFill: {
    height: "100%",
    borderRadius: 4,
    transition: "width 0.3s ease, background 0.3s ease",
  },
  progressMeta: {
    display: "flex",
    justifyContent: "space-between",
    fontSize: 12,
    color: "#666",
    marginTop: 4,
  },
  cacheNote: { fontSize: 12, color: "#10b981", marginTop: 4 },
  error: {
    background: "#2a1a1a",
    border: "1px solid #5a2a2a",
    borderRadius: 8,
    padding: "10px 14px",
    fontSize: 13,
    color: "#f87171",
    marginBottom: 16,
  },
  button: {
    width: "100%",
    padding: "14px 0",
    borderRadius: 10,
    background: "#6366f1",
    color: "#fff",
    border: "none",
    fontSize: 16,
    fontWeight: 700,
    cursor: "pointer",
    marginBottom: 16,
    transition: "background 0.2s",
  },
  notes: {
    fontSize: 12,
    color: "#555",
    lineHeight: 1.6,
    display: "flex",
    flexDirection: "column",
    gap: 4,
  },
};
