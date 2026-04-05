/**
 * BackendStatus — shows which compute backend is active and why.
 * Useful for debugging and user transparency.
 */

import React, { useEffect, useState } from "react";
import { detectBackends, type BackendCapabilities } from "@airllm/runtime";

export function BackendStatus() {
  const [backends, setBackends] = useState<BackendCapabilities[]>([]);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    detectBackends().then((b) => {
      setBackends(b);
      setLoading(false);
    });
  }, []);

  if (loading) {
    return <div style={styles.container}><span style={styles.dim}>Detecting backends...</span></div>;
  }

  return (
    <div style={styles.container}>
      <div style={styles.title}>Compute Backends</div>
      <div style={styles.list}>
        {backends.map((b) => (
          <BackendRow key={b.name} backend={b} />
        ))}
      </div>
    </div>
  );
}

function BackendRow({ backend }: { backend: BackendCapabilities }) {
  const throughputColor: Record<string, string> = {
    fast: "#10b981",
    medium: "#f59e0b",
    slow: "#f97316",
    "very-slow": "#ef4444",
  };

  return (
    <div style={{ ...styles.row, opacity: backend.available ? 1 : 0.4 }}>
      <div style={styles.rowLeft}>
        <span style={backend.available ? styles.checkOn : styles.checkOff}>
          {backend.available ? "✓" : "✗"}
        </span>
        <span style={styles.backendName}>{backend.name.toUpperCase()}</span>
        {!backend.available && backend.reason && (
          <span style={styles.reason}>{backend.reason}</span>
        )}
      </div>
      <div style={styles.rowRight}>
        <span style={{ ...styles.throughput, color: throughputColor[backend.estimatedThroughput] ?? "#888" }}>
          {backend.estimatedThroughput}
        </span>
        <span style={styles.maxSize}>{backend.maxModelSize}</span>
      </div>
    </div>
  );
}

const styles: Record<string, React.CSSProperties> = {
  container: {
    background: "#1a1a1a",
    border: "1px solid #2a2a2a",
    borderRadius: 10,
    padding: 14,
  },
  title: { fontSize: 12, fontWeight: 600, color: "#888", marginBottom: 10, textTransform: "uppercase", letterSpacing: "0.05em" },
  list: { display: "flex", flexDirection: "column", gap: 6 },
  row: { display: "flex", justifyContent: "space-between", alignItems: "center", fontSize: 13 },
  rowLeft: { display: "flex", alignItems: "center", gap: 8 },
  rowRight: { display: "flex", alignItems: "center", gap: 12 },
  checkOn: { color: "#10b981", fontWeight: 700, width: 14 },
  checkOff: { color: "#ef4444", fontWeight: 700, width: 14 },
  backendName: { fontWeight: 600, color: "#e0e0e0", fontFamily: "monospace", fontSize: 12 },
  reason: { fontSize: 11, color: "#555", maxWidth: 200, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" },
  throughput: { fontSize: 11, fontWeight: 600 },
  maxSize: { fontSize: 11, color: "#555", maxWidth: 160, textAlign: "right" },
  dim: { color: "#555", fontSize: 13 },
};
