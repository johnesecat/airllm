import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig({
  plugins: [react()],
  base: process.env["VITE_BASE_URL"] ?? "/",
  build: {
    target: "es2022",
    outDir: "dist",
  },
  optimizeDeps: {
    exclude: ["@airllm/runtime"],
  },
  server: {
    port: 3000,
    headers: {
      // Required for SharedArrayBuffer (WASM SIMD backend)
      "Cross-Origin-Opener-Policy": "same-origin",
      "Cross-Origin-Embedder-Policy": "require-corp",
    },
  },
});
