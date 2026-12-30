// SPDX-License-Identifier: CC-BY-NC-SA-4.0
import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import { viteSingleFile } from "vite-plugin-singlefile";

const BACKEND_TARGET = process.env.SAY_A_API_ORIGIN || "http://127.0.0.1:8877";

export default defineConfig({
  plugins: [react(), viteSingleFile()],
  server: {
    host: "127.0.0.1",
    port: 5173,
    proxy: {
      "/api": BACKEND_TARGET,
      "/v1": BACKEND_TARGET,
      "/health": BACKEND_TARGET,
      "/docs": BACKEND_TARGET,
      "/openapi.json": BACKEND_TARGET,
    },
  },
  build: {
    target: "es2020",
    outDir: "dist",
    emptyOutDir: true,
    assetsInlineLimit: 100_000_000,
    cssCodeSplit: false,
    sourcemap: false,
  },
});
