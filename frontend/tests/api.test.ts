import { afterEach, describe, expect, it, vi } from "vitest";
import { api, errorMessage } from "../src/services/api";

afterEach(() => vi.unstubAllGlobals());

describe("api client", () => {
  it("keeps the JSON content type when a caller adds headers", async () => {
    const fetch = vi.fn(async (_url: string, _init: RequestInit) => new Response("{}"));
    vi.stubGlobal("fetch", fetch);
    await api("/health", { headers: { "X-Trace": "1" } });
    const [url, init] = fetch.mock.calls[0];
    expect(url).toBe("/api/v1/health");
    expect(init.headers).toEqual({ "Content-Type": "application/json", "X-Trace": "1" });
  });

  it("throws the reason the API gave", async () => {
    vi.stubGlobal("fetch", async () => new Response('{"detail":"unknown policy x"}', { status: 422 }));
    await expect(api("/experiments")).rejects.toThrow("unknown policy x");
  });

  it("reads field errors and survives a non-JSON body", () => {
    const body = JSON.stringify({ detail: [{ loc: ["body", "horizon"], msg: "too large" }] });
    expect(errorMessage(422, body)).toBe("horizon: too large");
    expect(errorMessage(502, "<html>")).toContain("502");
  });
});
