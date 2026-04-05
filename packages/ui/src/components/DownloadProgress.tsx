/**
 * DownloadProgress — detailed shard-by-shard download visualization.
 * Shows individual shard progress bars, network speed graph, and ETA.
 */

import React, { useEffect, useRef, useState } from "react";
import type { DownloadProgress as DLProgress } from "@airllm/runtime";

interface DownloadProgressProps {
  progress: DLProgress;
}

interface SpeedSample {
  time: number;
  bytes: number;
}

export function DownloadProgressView({ progress }: DownloadProgressProps) {
  const [speedHistory, setSpeedHistory] = useState<SpeedSample[]>([]);
  const canvasRef = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    setSpeedHistory((prev) => {
      const next = [
        ...prev.slice(-29),
        { time: Date.now(), bytes: progress.speedBytesPerSec },
      ];
      return next;
    });
  }, [progress.speedBytesPerSec]);

  // Draw speed graph on canvas
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || speedHistory.length < 2) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const { width, height } = canvas;
    ctx.clearRect(0, 0, width, height);

    const maxSpeed = Math.max(...speedHistory.map((s) => s.bytes), 1);
    const points = speedHistory.map((s, i) => ({
      x: (i / (speedHistory.length - 1)) * width,
      y: height - (s.bytes / maxSpeed) * height * 0.9,
    }));

    // Fill area under curve
    ctx.beginPath();
    ctx.moveTo(0, height);
    for (const p of points) ctx.lineTo(p.x, p.y);
    ctx.lineTo(width, height);
    ctx.closePath();
    ctx.fillStyle = "rgba(99, 102, 241, 0.15)";
    ctx.fill();

    // Draw line
    ctx.beginPath();
    ctx.moveTo(points[0]!.x, points[0]!.y);
    for (const p of points.slice(1)) ctx.lineTo(p.x, p.y);
    ctx.strokeStyle = "#6366f1";
    ctx.lineWidth = 2;
    ctx.stroke();
  }, [speedHistory]);

  const pct = Math.round(
    (progress.downloadedBytes / Math.max(progress.totalBytes, 1)) * 100,
  );

  return (
    <div style={styles.container}>
      {/* Overall progress */}
      <div style={styles.section}>
        <div style={styles.row}>
          <span style={styles.label}>Overall</span>
          <span style={styles.value}>{pct}%</span>
        </div>
        <div style={styles.track}>
          <div style={{ ...styles.fill, width: `${pct}%` }} />
        </div>
        <div style={styles.meta}>
          <span>{formatBytes(progress.downloadedBytes)} / {formatBytes(progress.totalBytes)}</span>
          <span style={{ color: "#10b981" }}>
            {progress.cachedBytes > 0 && `${formatBytes(progress.cachedBytes)} cached`}
          </span>
        </div>
      </div>

      {/* Current shard */}
      {progress.currentShard && (
        <div style={styles.section}>
          <div style={styles.row}>
            <span style={styles.label}>Current shard</span>
            <span style={{ ...styles.value, fontFamily: "monospace", fontSize: 11 }}>
              {progress.currentShard.split("/").pop()}
            </span>
          </div>
        </div>
      )}

      {/* Speed graph */}
      <div style={styles.section}>
        <div style={styles.row}>
          <span style={styles.label}>Download speed</span>
          <span style={styles.value}>{formatSpeed(progress.speedBytesPerSec)}</span>
        </div>
        <canvas
          ref={canvasRef}
          width={300}
          height={48}
          style={styles.canvas}
        />
      </div>

      {/* Stats row */}
      <div style={styles.statsRow}>
        <StatBox
          label="Layers"
          value={`${progress.layersLoaded} / ${progress.totalLayers}`}
        />
        <StatBox
          label="ETA"
          value={formatETA(progress.etaSeconds)}
        />
        <StatBox
          label="Speed"
          value={formatSpeed(progress.speedBytesPerSec)}
        />
      </div>
    </div>
  );
}

function StatBox({ label, value }: { label: string; value: string }) {
  return (
    <div style={styles.statBox}>
      <div style={styles.statLabel}>{label}</div>
      <div style={styles.statValue}>{value}</div>
    </div>
  );
}

function formatBytes(bytes: number): string {
  if (bytes < 1024 ** 2) return `${(bytes / 1024).toFixed(0)} KB`;
  if (bytes < 1024 ** 3) return `${(bytes / 1024 ** 2).toFixed(1)} MB`;
  return `${(bytes / 1024 ** 3).toFixed(2)} GB`;
}

function formatSpeed(bps: number): string {
  if (bps < 1024) return `${bps.toFixed(0)} B/s`;
  if (bps < 1024 ** 2) return `${(bps / 1024).toFixed(0)} KB/s`;
  return `${(bps / 1024 ** 2).toFixed(1)} MB/s`;
}

function formatETA(sec: number): string {
  if (!isFinite(sec) || sec <= 0) return "—";
  if (sec < 60) return `${Math.round(sec)}s`;
  if (sec < 3600) return `${Math.floor(sec / 60)}m ${Math.round(sec % 60)}s`;
  return `${Math.floor(sec / 3600)}h ${Math.floor((sec % 3600) / 60)}m`;
}

const styles: Record<string, React.CSSProperties> = {
  container: { display: "flex", flexDirection: "column", gap: 12 },
  section: { display: "flex", flexDirection: "column", gap: 4 },
  row: { display: "flex", justifyContent: "space-between", alignItems: "center" },
  label: { fontSize: 12, color: "#888" },
  value: { fontSize: 12, color: "#e0e0e0", fontWeight: 600 },
  track: { height: 6, background: "#2a2a2a", borderRadius: 3, overflow: "hidden" },
  fill: {
    height: "100%",
    background: "linear-gradient(90deg, #6366f1, #8b5cf6)",
    borderRadius: 3,
    transition: "width 0.4s ease",
  },
  meta: { display: "flex", justifyContent: "space-between", fontSize: 11, color: "#555" },
  canvas: {
    width: "100%",
    height: 48,
    background: "#0d0d0d",
    borderRadius: 6,
    display: "block",
  },
  statsRow: { display: "flex", gap: 8 },
  statBox: {
    flex: 1,
    background: "#141414",
    border: "1px solid #2a2a2a",
    borderRadius: 8,
    padding: "8px 12px",
    textAlign: "center",
  },
  statLabel: { fontSize: 10, color: "#555", textTransform: "uppercase", letterSpacing: "0.05em" },
  statValue: { fontSize: 14, fontWeight: 700, color: "#e0e0e0", fontFamily: "monospace", marginTop: 2 },
};
