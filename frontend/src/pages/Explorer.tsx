import { useState } from "react";
import ErrorNote from "../components/ErrorNote";
import Page from "../components/Page";
import { api, post } from "../services/api";
import { count, offerName, percent, sentence, words } from "../services/format";

const profiles: Record<string, Record<string, string | number>> = {
  "New customer": { customer_tenure_days: 12, purchase_frequency: 0, historical_spending: 40, cart_value: 55, previous_campaign_response: 0.1, session_activity: 0.8, device_type: "mobile", customer_segment: "new" },
  "Loyal customer": { customer_tenure_days: 900, purchase_frequency: 14, historical_spending: 3200, cart_value: 180, previous_campaign_response: 0.7, session_activity: 0.6, device_type: "desktop", customer_segment: "loyal" },
  "High-value customer": { customer_tenure_days: 640, purchase_frequency: 10, historical_spending: 3800, cart_value: 310, previous_campaign_response: 0.5, session_activity: 0.5, device_type: "desktop", customer_segment: "returning" },
  "Price-sensitive customer": { customer_tenure_days: 200, purchase_frequency: 3, historical_spending: 220, cart_value: 70, previous_campaign_response: 0.8, session_activity: 0.9, device_type: "mobile", customer_segment: "returning" },
  "Returning customer": { customer_tenure_days: 180, purchase_frequency: 4, historical_spending: 800, cart_value: 120.5, previous_campaign_response: 0.4, session_activity: 0.7, device_type: "mobile", customer_segment: "returning" },
};

const UNIT = ["conversion", "ctr", "retention"];
const REASONS: Record<string, string> = {
  exploration_floor: "picked at random, because the policy explored too little",
  guardrail_budget: "fallback, because the offer the policy wanted no longer fits the budget",
  guardrail_kill_switch: "fallback, because the kill switch is on",
};

function reason({ decision_reason: code, exploration }: any) {
  if (REASONS[code]) return REASONS[code];
  if (code.startsWith("guardrail_")) return `fallback, because the ${words(code.slice(10))} limit stopped this experiment`;
  return exploration ? "to learn more about this offer" : "looks best for this customer";
}

function Tag({ decision }: { decision: any }) {
  const { experiment } = decision;
  // While a limit has stopped the experiment, the policy is not asked and expects nothing.
  const asked = !decision.decision_reason.startsWith("guardrail_") || decision.decision_reason === "guardrail_budget";
  const estimate = UNIT.includes(experiment.reward_type) ? percent(decision.expected_reward, 1) : decision.expected_reward.toFixed(2);
  return (
    <div aria-live="polite">
      <div className="relative max-w-lg rounded-md border-2 border-[#15191b] bg-[#ffd21f] py-5 pl-14 pr-6 text-[#15191b]">
        <span aria-hidden className="absolute left-5 top-1/2 h-4 w-4 -translate-y-1/2 rounded-full border-2 border-[#15191b] bg-page" />
        <div className="text-sm">Offer for: {decision.label.toLowerCase()}</div>
        <div className="mt-1 text-[34px] font-extrabold leading-tight tracking-tight">{offerName(decision.selected_action)}</div>
      </div>
      <dl className="mt-6 grid max-w-lg grid-cols-[auto_minmax(0,1fr)] gap-x-6 gap-y-2 text-sm">
        <dt className="text-muted">Chance of this offer</dt><dd className="font-medium">{percent(decision.action_probability, 1)}</dd>
        <dt className="text-muted">Expected {words(experiment.reward_type)}</dt><dd className="font-medium">{asked ? estimate : "not estimated"}</dd>
        <dt className="text-muted">Why this offer</dt><dd className="font-medium">{reason(decision)}</dd>
        <dt className="text-muted">Experiment</dt><dd className="font-medium">{experiment.name}, <code>{experiment.policy_name}</code></dd>
      </dl>
      <details className="mt-6 max-w-lg text-sm">
        <summary className="cursor-pointer text-accent">API response</summary>
        <pre className="mt-2 overflow-auto rounded bg-soft p-3">{JSON.stringify(decision.response, null, 2)}</pre>
      </details>
    </div>
  );
}

export default function Explorer() {
  const [decision, setDecision] = useState<any>(null);
  const [error, setError] = useState("");
  async function decide(label: string) {
    // Use a running experiment. One that was paused or stopped stays that way.
    let experiment = (await api<any[]>("/experiments")).find((row) => row.status === "running");
    if (!experiment) {
      const draft = { name: "live-demo", policy_name: "linucb_epsilon", reward_type: "net_profit" };
      experiment = { ...draft, ...(await post("/experiments", draft)) };
      await post(`/experiments/${experiment.id}/start`);
    }
    const response = await post("/decisions", { experiment_id: experiment.id, user_id: label, context: profiles[label] });
    setDecision({ label, experiment, response, ...response });
  }
  async function recommend(label: string) {
    setError("");
    await decide(label).catch((err) => setError((err as Error).message));
  }
  return (
    <Page title="Offers" lead="Pick a customer and the running policy chooses an offer. The decision is recorded like any other.">
      <ErrorNote message={error} />
      <div className="grid gap-x-14 gap-y-10 lg:grid-cols-[minmax(0,1fr)_minmax(0,1.25fr)]">
        <ul className="border-t border-line">
          {Object.entries(profiles).map(([label, profile]) => (
            <li key={label} className="border-b border-line">
              <button
                className={`block w-full px-3 py-3 text-left hover:bg-soft ${decision?.label === label ? "bg-soft" : ""}`}
                aria-pressed={decision?.label === label}
                onClick={() => recommend(label)}
              >
                <span className="font-semibold">{label}</span>
                <span className="mt-0.5 block text-sm text-muted">
                  Cart {profile.cart_value}, {profile.purchase_frequency} earlier orders, {count(Number(profile.customer_tenure_days))} days with the shop, {sentence(String(profile.device_type)).toLowerCase()}
                </span>
              </button>
            </li>
          ))}
        </ul>
        {decision ? <Tag decision={decision} /> : <p className="text-muted">Choose a customer to see their offer.</p>}
      </div>
    </Page>
  );
}
