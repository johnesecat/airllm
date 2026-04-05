/**
 * LayerViz — real-time visualization of layer-by-layer model loading.
 * Shows each transformer layer as a block, highlighting the active one.
 * Displays memory usage and per-layer timing.
 */

import React, { useEffect, useRef, useState } from "react";

interface LayerVizProps {
  activeLayer: number;   // currently loading/running layer (-1 = idle)
  totalLayers: number;   // total number of transformer layers
  layerTimings?: number[]; // ms per layer (optional)
}

export function LayerViz({ activeLayer, totalLayers, layerTimings = [] }: LayerVizProps) {
  const [completedLayers, setCompletedLayers] = useState<Set<number>>(new Set());
  const prevActive = useRef(-1);

  useEffect(() => {
    if (activeLayer > 0 && prevActive.current !== activeLayer) {
      setCompletedLayers((prev) => {
        const next = new Set(prev);
        if (prevActive.current >= 0) next.add(prevActive.current);
        return next;
      });
      prevActive.current = activeLayer;
    }
    if (activeLayer === -1) {
      setCompletedLayers(new Set());
      prevActive.current = -1;
    }
  }, [activeLayer]);

  const cols = Math.min(totalLayers, 16);
  const rows = Math.ceil(totalLayers / cols);

  return (
    <div style={styles.container}>
      <div style={styles.header}>
        <span style={styles.title}>Layer Execution</span>
        <span style={styles.counter}>
          {activeLayer > 0 ? `${activeLayer} / ${totalLayers}` : "Idle"}
        </span>
      </div>

      {/* Layer grid */}
      <div
        style={{
          ...styles.grid,
          gridTemplateColumns: `repeat(${cols}, 1fr)`,
        }}
      >
        {Array.from({ length: totalLayers }, (_, i) => {
          const isActive = i + 1 === activeLayer;
          const isDone = completedLayers.has(i + 1);
          const timing = layerTimings[i];

          return (
            <div
              key={i}
              title={`Layer ${i + 1}${timing ? ` — ${timing}ms` : ""}`}
              style={{
                ...styles.layerBlock,
                background: isActive
                  ? "#6366f1"
                  : isDone
                  ? "#10b981"
                  : "#2a2a2a",
                boxShadow: isActive ? "0 0 8px #6366f1" : "none",
                transform: isActive ? "scale(1.15)" : "scale(1)",
              }}
            />
          );
        })}
      </div>

      {/* Legend */}
      <div style={styles.legend}>
        <LegendItem color="#2a2a2a" label="Pending" />
        <LegendItem color="#6366f1" label="Active" />
        <LegendItem color="#10b981" label="Done" />
      </div>

      {/* Progress bar */}
      {totalLayers > 0 && (
        <div style={styles.progressTrack}>
          <div
            style={{
              ...styles.progressFill,
              width: `${(completedLayers.size / totalLayers) * 100}%`,
            }}
          />
        </div>
      )}

      {/* Timing stats */}
      {layerTimings.length > 0 && (
        <div style={styles.stats}>
          <Stat
            label="Avg"
            value={`${Math.round(layerTimings.reduce((a, b) => a + b, 0) / layerTimings.length)}ms`}
          />
          <Stat
            label="Max"
            value={`${Math.max(...layerTimings)}ms`}
          />
          <Stat
            label="Total"
            value={`${(layerTimings.reduce((a, b) => a + b, 0) / 1000).toFixed(1)}s`}
          />
        </div>
      )}
    </div>
  );
}

function LegendItem({ color, label }: { color: string; label: string }) {
  return (
    <div style={{ display: "flex", alignItems: "center", gap: 6, fontSize: 12, color: "#888" }}>
      <div style={{ width: 10, height: 10, borderRadius: 2, background: color }} />
      {label}
    </div>
  );
}

function Stat({ label, value }: { label: string; value: string }) {
  return (
    <div style={{ textAlign: "center" }}>
      <div style={{ fontSize: 11, color: "#666" }}>{label}</div>
      <div style={{ fontSize: 14, fontWeight: 600, color: "#e0e0e0" }}>{value}</div>
    </div>
  );
}

const styles: Record<string, React.CSSProperties> = {
  container: {
    background: "#1a1a1a",
    border: "1px solid #2a2a2a",
    borderRadius: 12,
    padding: 16,
  },
  header: {
    display: "flex",
    justifyContent: "space-between",
    alignItems: "center",
    marginBottom: 12,
  },
  title: { fontSize: 14, fontWeight: 600, color: "#e0e0e0" },
  counter: { fontSize: 13, color: "#888", fontFamily: "monospace" },
  grid: {
    display: "grid",
    gap: 3,
    marginBottom: 12,
  },
  layerBlock: {
    height: 14,
    borderRadius: 3,
    transition: "background 0.2s, transform 0.15s, box-shadow 0.2s",
    cursor: "default",
  },
  legend: {
    display: "flex",
    gap: 16,
    marginBottom: 10,
  },
  progressTrack: {
    height: 4,
    background: "#2a2a2a",
    borderRadius: 2,
    overflow: "hidden",
    marginBottom: 12,
  },
  progressFill: {
    height: "100%",
    background: "#10b981",
    borderRadius: 2,
    transition: "width 0.3s ease",
  },
  stats: {
    display: "flex",
    justifyContent: "space-around",
    paddingTop: 8,
    borderTop: "1px solid #2a2a2a",
  },
};
