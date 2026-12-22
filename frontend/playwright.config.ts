import { defineConfig } from "@playwright/test";

// Point E2E_BASE_URL at another dashboard to keep test data out of your own database.
const baseURL = process.env.E2E_BASE_URL ?? "http://127.0.0.1:5176";

export default defineConfig({
  testDir: "./e2e",
  timeout: 30000,
  use: { baseURL },
  webServer: {
    command: "npm run dev -- --host 127.0.0.1",
    url: baseURL,
    reuseExistingServer: true,
  },
});
