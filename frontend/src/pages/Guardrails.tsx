import { FormEvent, useEffect, useState } from "react";
import Button from "../components/Button";
import ErrorNote from "../components/ErrorNote";
import Figures from "../components/Figures";
import Page, { Section } from "../components/Page";
import { api, post } from "../services/api";
import { count, offerName, sentence, words } from "../services/format";

const LIMITS: [string, string, string][] = [
  ["max_discount_budget", "Offer budget", "Offers that no longer fit are replaced by the fallback"],
  ["min_exploration_rate", "Least exploration", "Share of decisions drawn at random when a policy explores less"],
  ["min_conversion", "Lowest conversion", "An experiment clearly below this is stopped"],
  ["min_net_profit", "Lowest net profit per customer", "An experiment clearly below this is stopped"],
  ["max_latency_ms", "Slowest decision, in ms", "When 5% of decisions take longer, all experiments are stopped"],
];

export default function Guardrails() {
  const [status, setStatus] = useState<any>(null);
  const [draft, setDraft] = useState<Record<string, string>>({});
  const [names, setNames] = useState<Record<string, string>>({});
  const [error, setError] = useState("");
  function show(body: any) {
    setStatus(body);
    setDraft(Object.fromEntries(LIMITS.map(([key]) => [key, String(body.limits[key])])));
  }
  async function act(action: () => Promise<any>) {
    setError("");
    try {
      show(await action());
    } catch (err) {
      setError((err as Error).message);
    }
  }
  useEffect(() => {
    act(() => api("/guardrails"));
    // Only for readable names. Without them the list shows ids.
    api<any[]>("/experiments").then((rows) => setNames(Object.fromEntries(rows.map((row) => [row.id, row.name])))).catch(() => undefined);
  }, []);
  const change = (body: unknown) => act(() => api("/guardrails", { method: "PUT", body: JSON.stringify(body) }));
  function save(event: FormEvent) {
    event.preventDefault();
    const empty = LIMITS.find(([key]) => draft[key].trim() === "");
    if (empty) return setError("Every limit needs a value.");
    change(Object.fromEntries(LIMITS.map(([key]) => [key, Number(draft[key])])));
  }
  const killed = status?.limits.kill_switch;
  const tripped = Object.entries<string>(status?.tripped ?? {});
  return (
    <Page
      title="Safety"
      lead="When a limit is reached, customers get the fallback offer."
      actions={status && (killed
        ? <Button onClick={() => change({ kill_switch: false })}>Resume serving offers</Button>
        : <Button danger onClick={() => change({ kill_switch: true })}>Stop all offers</Button>)}
    >
      <ErrorNote message={error} />
      {killed && <p className="mb-6 rounded border border-bad px-3.5 py-2.5 text-sm font-medium text-bad">The kill switch is on. Every customer gets the fallback offer.</p>}
      {status && (
        <>
          <Figures
            items={[
              { label: "Status", value: status.ok ? "All within limits" : <span className="text-bad">Needs attention</span>, note: status.breaches.map(sentence).join(", ") || undefined },
              { label: "Budget left", value: count(Math.round(status.budget_left)), note: `${count(Math.round(status.spent))} spent` },
              { label: "Decision time", value: status.p95_latency_ms ? `${status.p95_latency_ms.toFixed(1)} ms` : "–", note: status.p95_latency_ms ? "95% are faster" : undefined },
              { label: "Fallback offer", value: offerName(status.fallback_action) },
            ]}
          />
          {tripped.length > 0 && (
            <Section title="Stopped by a limit" className="mb-10">
              <ul className="max-w-2xl border-t border-line">
                {tripped.map(([scope, reason]) => (
                  <li key={scope} className="flex flex-wrap items-center justify-between gap-3 border-b border-line py-2.5 text-sm">
                    <span className="min-w-0">{scope === "*" ? "All experiments" : names[scope] ?? scope}: {words(reason)}</span>
                    <Button quiet onClick={() => act(() => post("/guardrails/reset", { scope }))}>Let it serve again</Button>
                  </li>
                ))}
              </ul>
            </Section>
          )}
          <Section title="Limits" className="max-w-2xl">
            <form onSubmit={save}>
              {LIMITS.map(([key, label, note]) => (
                <div key={key} className="flex flex-wrap items-center justify-between gap-x-8 gap-y-2 border-t border-line py-3">
                  <div className="min-w-0 flex-1 basis-64">
                    <label htmlFor={key} className="font-medium">{label}</label>
                    <p id={`${key}-note`} className="text-sm text-muted">{note}</p>
                  </div>
                  <input id={key} aria-describedby={`${key}-note`} type="number" step="any" className="control max-w-36 text-right tabular-nums" value={draft[key] ?? ""} onChange={(e) => setDraft({ ...draft, [key]: e.target.value })} />
                </div>
              ))}
              <div className="border-t border-line pt-4"><Button type="submit">Save limits</Button></div>
            </form>
          </Section>
        </>
      )}
    </Page>
  );
}
