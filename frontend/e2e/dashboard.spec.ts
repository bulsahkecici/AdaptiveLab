import { expect, test } from "@playwright/test";

// Needs the API on 8020 and some traffic: `make dev`, then `make traffic`.

test("overview and lab talk to the local API", async ({ page }) => {
  await page.goto("/");
  await expect(page.getByRole("heading", { name: "Overview" })).toBeVisible();
  await page.getByRole("link", { name: "Lab", exact: true }).click();
  await page.getByRole("button", { name: "Run simulation" }).click();
  await expect(page.getByText("Total reward")).toBeVisible({ timeout: 15000 });
});

test("lab explains an impossible combination", async ({ page }) => {
  await page.goto("/lab");
  await page.locator("select").first().selectOption("linucb");
  await page.getByRole("button", { name: "Run simulation" }).click();
  await expect(page.getByRole("alert")).toContainText("needs a contextual environment");
});

test("drift page shows the alarm raised by live traffic", async ({ page }) => {
  await page.goto("/monitoring");
  // Other tests add newer experiments, and the page opens on the newest one.
  const traffic = page.locator("option", { hasText: "simulated-traffic" }).first();
  await page.getByLabel("Experiment").selectOption((await traffic.getAttribute("value"))!);
  await expect(page.getByText("Reward dropped")).toBeVisible();
});

test("off-policy page compares estimates with the true value", async ({ page }) => {
  await page.goto("/ope");
  await page.getByRole("button", { name: "Run evaluation" }).click();
  await expect(page.getByText("True value", { exact: true })).toBeVisible({ timeout: 15000 });
  await expect(page.getByText("from the simulator", { exact: true })).toBeVisible();
  await expect(page.locator("tbody tr")).toHaveCount(5);
});
