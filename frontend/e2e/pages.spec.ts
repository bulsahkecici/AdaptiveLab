import { expect, test, type Page } from "@playwright/test";

// Needs the API on 8020 and some traffic: `make dev`, then `make traffic`.

const PAGES: [string, string][] = [
  ["/", "Overview"],
  ["/experiments", "Experiments"],
  ["/lab", "Lab"],
  ["/comparison", "Compare"],
  ["/explorer", "Offers"],
  ["/monitor", "Live traffic"],
  ["/rewards", "Rewards"],
  ["/uplift", "Uplift"],
  ["/ope", "Off-policy evaluation"],
  ["/drift", "Drift lab"],
  ["/registry", "Policies"],
  ["/rollout", "Rollout"],
  ["/monitoring", "Drift alarms"],
  ["/guardrails", "Safety"],
  ["/fairness", "Fairness"],
  ["/benchmarks", "Benchmarks"],
  ["/methodology", "Method notes"],
];

for (const [path, heading] of PAGES) {
  test(`${path} opens without errors`, async ({ page }) => {
    const problems: string[] = [];
    page.on("console", (message) => message.type() === "error" && problems.push(message.text()));
    page.on("pageerror", (error) => problems.push(String(error)));
    await page.goto(path);
    await expect(page.getByRole("heading", { name: heading, exact: true })).toBeVisible();
    await page.waitForLoadState("networkidle", { timeout: 2000 }).catch(() => undefined); // some pages poll
    await expect(page.getByRole("alert")).toHaveCount(0);
    expect(problems).toEqual([]);
  });
}

async function click(page: Page, name: string) {
  await page.getByRole("button", { name }).click();
}

test("an experiment can be created, started, paused, and stopped", async ({ page }) => {
  const name = `e2e-${Date.now()}`;
  await page.goto("/experiments");
  await page.getByLabel("Name").fill(name);
  await click(page, "Create experiment");
  const row = page.locator("tbody tr", { hasText: name });
  await expect(row).toContainText("Draft");
  for (const [button, status] of [["Start", "Running"], ["Pause", "Paused"], ["Stop", "Stopped"]]) {
    await row.getByRole("button", { name: button }).click();
    await expect(row).toContainText(status);
  }
});

test("a long experiment name leaves the buttons on the screen", async ({ page }) => {
  await page.goto("/experiments");
  await page.getByLabel("Name").fill(`${Date.now()}${"x".repeat(180)}`);
  await click(page, "Create experiment");
  const start = page.locator("tbody tr").first().getByRole("button", { name: "Start" });
  await expect(page.locator("tbody tr").first()).toContainText("x".repeat(180));
  await expect(start).toBeInViewport({ ratio: 1 });
});

test("the lab accepts as many options as the API", async ({ page }) => {
  await page.goto("/lab");
  await page.getByLabel("Options").fill("20");
  await click(page, "Run simulation");
  await expect(page.getByText("Option 20", { exact: true })).toBeVisible();
  await expect(page.getByRole("alert")).toHaveCount(0);
});

test("the budget in the lab runs out", async ({ page }) => {
  await page.goto("/lab");
  await page.getByLabel("Situation").selectOption("budget");
  await click(page, "Run simulation");
  await expect(page.getByText("the budget ran out")).toBeVisible();
});

test("the explorer serves a decision and leaves stopped experiments alone", async ({ page, request }) => {
  const created = await (await request.post("/api/v1/experiments", { data: { name: "stopped-e2e" } })).json();
  await request.post(`/api/v1/experiments/${created.id}/stop`);
  await page.goto("/explorer");
  await click(page, "New customer");
  await expect(page.getByText("Offer for: new customer")).toBeVisible();
  await page.getByText("API response").click();
  await expect(page.locator("pre")).toContainText("action_probability");
  const after = await (await request.get(`/api/v1/experiments/${created.id}`)).json();
  expect(after.status).toBe("stopped");
});

test("comparison and drift lab fill their tables", async ({ page }) => {
  await page.goto("/comparison");
  await click(page, "Run comparison");
  await expect(page.locator("tbody tr")).toHaveCount(4);
  await page.goto("/drift");
  await click(page, "Run comparison");
  await expect(page.locator("tbody tr")).toHaveCount(4);
});

test("uplift is scored on held-out customers", async ({ page }) => {
  await page.goto("/uplift");
  await click(page, "Run uplift evaluation");
  await expect(page.locator("dl > div", { hasText: "held-out customers" })).toContainText("750");
});

test("a benchmark job finishes", async ({ page }) => {
  await page.goto("/benchmarks");
  await click(page, "Run benchmark");
  await expect(page.getByText("Job status: Completed")).toBeVisible({ timeout: 25000 });
  await expect(page.locator("tbody tr")).toHaveCount(18);
});

test("a policy is validated and rolled out to an experiment", async ({ page, request }) => {
  test.setTimeout(90000);
  const { id } = await (await request.post("/api/v1/experiments", { data: { name: `rollout-${Date.now()}`, policy_name: "random", reward_type: "conversion" } })).json();
  await request.post(`/api/v1/experiments/${id}/start`);
  async function serve(n: number) {
    for (let i = 0; i < n; i++) {
      const data = { experiment_id: id, user_id: `u${i}`, context: { cart_value: 80 } };
      const decision = await (await request.post("/api/v1/decisions", { data })).json();
      await request.post(`/api/v1/decisions/${decision.decision_id}/reward`, { data: { converted: i % 4 === 0 } });
    }
  }
  await serve(210);
  await page.goto("/registry");
  await page.getByLabel("Algorithm").selectOption("linucb");
  const [created] = await Promise.all([page.waitForResponse((r) => r.url().endsWith("/policies") && r.request().method() === "POST"), click(page, "Register policy")]);
  const policyId = (await created.json()).id;
  const policy = page.locator(`[data-policy="${policyId}"]`);
  await expect(policy).toContainText("Draft");
  await page.getByLabel("Validate for").selectOption("conversion");
  await policy.getByRole("button", { name: "Validate" }).click();
  await expect(policy).toContainText("Validated", { timeout: 40000 });
  await expect(policy).toContainText("Gain over random offers");

  await page.goto("/rollout");
  await page.getByLabel("Experiment", { exact: true }).selectOption(id);
  await page.getByLabel("Validated policy").selectOption(policyId);
  await click(page, "Start rollout");
  await expect(page.getByText("linucb replacing random")).toBeVisible();
  await click(page, "Next stage");
  await expect(page.getByRole("alert")).toContainText("0 of 200 outcomes observed");
  await serve(200);
  await click(page, "Next stage");
  await expect(page.locator("[aria-current=step]")).toContainText("Canary");
  await click(page, "Roll back");
  await expect(page.getByText("Rolled back: requested by an operator")).toBeVisible();
});

test("the rehearsal runs every stage", async ({ page }) => {
  test.setTimeout(120000); // six seconds on an idle machine, much longer on a busy one
  await page.goto("/rollout");
  await click(page, "Run rehearsal");
  await expect(page.locator("li", { hasText: "Monitoring" }).getByText("Passed")).toBeVisible({ timeout: 100000 });
  await expect(page.getByText("Not run")).toHaveCount(0);
});

test("limits and the kill switch can be changed", async ({ page, request }) => {
  await page.goto("/guardrails");
  const before = (await (await request.get("/api/v1/guardrails")).json()).limits;
  const budget = page.getByLabel("Offer budget");
  await budget.fill("");
  await click(page, "Save limits");
  await expect(page.getByRole("alert")).toContainText("needs a value");
  await budget.fill("123456");
  await click(page, "Save limits");
  await expect(page.getByRole("alert")).toHaveCount(0);
  await click(page, "Stop all offers");
  await expect(page.getByText("The kill switch is on")).toBeVisible();
  const during = (await (await request.get("/api/v1/guardrails")).json()).limits;
  await click(page, "Resume serving offers");
  await expect(page.getByRole("button", { name: "Stop all offers" })).toBeVisible();
  await request.put("/api/v1/guardrails", { data: { max_discount_budget: before.max_discount_budget } });
  expect(during).toEqual({ ...before, max_discount_budget: 123456, kill_switch: true });
});

test("the dashboard asks for a key when the API refuses it", async ({ page }) => {
  await page.route("**/api/v1/**", (route) =>
    route.request().headers()["x-api-key"] === "the-key" ? route.continue() : route.fulfill({ status: 401, json: { detail: "a valid X-API-Key header is required" } }),
  );
  await page.goto("/experiments");
  await page.getByLabel("This API needs a key").fill("the-key");
  await click(page, "Use key");
  await expect(page.getByRole("heading", { name: "Experiments" })).toBeVisible();
  await expect(page.getByLabel("This API needs a key")).toHaveCount(0);
  await expect(page.getByRole("alert")).toHaveCount(0);
});

test("a failing API is reported instead of hidden", async ({ page }) => {
  await page.route("**/api/v1/**", (route) => route.fulfill({ status: 500, body: "" }));
  for (const path of ["/", "/experiments", "/monitor", "/rewards", "/registry", "/rollout", "/monitoring", "/guardrails", "/fairness"]) {
    await page.goto(path);
    await expect(page.getByText("Request failed (500)")).toBeVisible();
  }
});

for (const width of [1280, 390]) {
  test(`the menu reaches every page at ${width} px`, async ({ page }) => {
    await page.setViewportSize({ width, height: 800 });
    await page.goto("/methodology");
    for (const [path, heading] of PAGES) {
      if (width === 390) await click(page, "Menu");
      await page.locator(`nav a[href="${path}"]`).click();
      await expect(page.getByRole("heading", { name: heading, exact: true })).toBeVisible();
      await page.waitForLoadState("networkidle", { timeout: 1000 }).catch(() => undefined);
      await page.waitForTimeout(150); // let the data render
      const overflow = await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth);
      expect(overflow, `${path} is wider than the screen`).toBeLessThanOrEqual(0);
    }
  });
}

test("the dark mode choice is remembered", async ({ page }) => {
  await page.goto("/");
  const background = () => page.evaluate(() => getComputedStyle(document.body).backgroundColor);
  const light = await background();
  await click(page, "Switch to dark mode");
  await expect.poll(background).not.toBe(light);
  const dark = await background();
  await page.reload();
  await expect.poll(background).toBe(dark);
  await click(page, "Switch to light mode");
  await expect.poll(background).toBe(light);
});

test("every customer on the offers page gets an offer", async ({ page }) => {
  await page.goto("/explorer");
  for (const customer of ["New customer", "Loyal customer", "High-value customer", "Price-sensitive customer", "Returning customer"]) {
    await click(page, customer);
    await expect(page.getByText(`Offer for: ${customer.toLowerCase()}`)).toBeVisible();
  }
  await expect(page.getByRole("alert")).toHaveCount(0);
});

test("the lab runs in every situation", async ({ page }) => {
  await page.goto("/lab");
  await page.getByLabel("Policy").selectOption("random");
  for (const situation of ["bernoulli", "contextual", "ecommerce", "budget"]) {
    await page.getByLabel("Situation").selectOption(situation);
    const [response] = await Promise.all([page.waitForResponse((r) => r.url().endsWith("/simulations")), click(page, "Run simulation")]);
    expect(response.status()).toBe(200);
    await expect(page.getByText("Rounds played")).toBeVisible();
    await expect(page.getByRole("alert")).toHaveCount(0);
  }
});
