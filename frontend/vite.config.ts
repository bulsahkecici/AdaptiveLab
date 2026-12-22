import react from "@vitejs/plugin-react";
import { loadEnv } from "vite";
import { defineConfig } from "vitest/config";

export default defineConfig(({ mode }) => {
  // Docker Compose points this at the api container. Locally the API is on port 8020.
  const target = loadEnv(mode, ".", "API_").API_PROXY_TARGET || "http://127.0.0.1:8020";
  return {
    plugins: [react()],
    server: { port: 5176, proxy: { "/api": target } },
    // e2e/ belongs to Playwright.
    test: { include: ["tests/**/*.test.{ts,tsx}"], environment: "jsdom" },
  };
});
