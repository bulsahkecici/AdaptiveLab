import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";
import Monitoring from "../src/pages/Monitoring";

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

function serve(experiments: object[]) {
  vi.stubGlobal("fetch", async () => Response.json({ detected: true, experiments, note: "note" }));
}

it("explains how to get data when no rewards have arrived", async () => {
  serve([]);
  render(<Monitoring />);
  expect(await screen.findByText(/No rewards have arrived yet/)).toBeTruthy();
});

it("shows the alarms the API reports", async () => {
  serve([
    {
      experiment_id: "e1", name: "offers", policy_name: "linucb", reward_type: "conversion",
      state: "drift_drop", rewards_seen: 180, warming_up: false, warmup: 50, statistic: 3.2, threshold: 30,
      window: 50, alarms: [{ t: 152, direction: "drop", statistic: 30.4 }], series: [],
    },
  ]);
  render(<Monitoring />);
  expect(await screen.findByText("Reward dropped")).toBeTruthy();
  expect(screen.getByText("152")).toBeTruthy();
  expect(screen.getByText("180")).toBeTruthy();
});

it("says so when the API is down", async () => {
  vi.stubGlobal("fetch", async () => new Response("", { status: 500 }));
  render(<Monitoring />);
  expect((await screen.findByRole("alert")).textContent).toContain("Is the API running?");
});
