import { useEffect, useState } from "react";
import { Lines } from "../components/charts";
import ErrorNote from "../components/ErrorNote";
import Figures from "../components/Figures";
import Page, { Section } from "../components/Page";
import { api } from "../services/api";
import { count } from "../services/format";

const EVERY = 2; // seconds
const KEPT = 90;

export default function Monitor() {
  const [metrics, setMetrics] = useState<any>(null);
  const [totals, setTotals] = useState<number[]>([]);
  const [error, setError] = useState("");
  useEffect(() => {
    const load = () =>
      api<any>("/monitoring/metrics")
        .then((data) => {
          setMetrics(data);
          setTotals((before) => [...before, data.total_decisions].slice(-KEPT));
          setError("");
        })
        .catch((err) => setError(err.message));
    load();
    const timer = setInterval(load, EVERY * 1000);
    return () => clearInterval(timer);
  }, []);
  const flow = totals.slice(1).map((total, i) => ({ ago: (i + 2 - totals.length) * EVERY, decisions: total - totals[i] }));
  const busy = flow.some((row) => row.decisions > 0);
  return (
    <Page title="Live traffic" lead="Decisions and outcomes as they reach the API. Refreshes every two seconds.">
      <ErrorNote message={error} />
      <Figures
        items={[
          { label: "Decisions", value: metrics ? count(metrics.total_decisions) : "…" },
          { label: "Outcomes received", value: metrics ? count(metrics.total_rewards) : "…" },
          { label: "Still waiting", value: metrics ? count(metrics.pending_rewards) : "…" },
          { label: "Latest policy", value: <span className="text-lg">{metrics ? metrics.current_policy ?? "None yet" : "…"}</span> },
        ]}
      />
      <Section title="New decisions" note={`Per ${EVERY} seconds, while this page is open.`}>
        {busy ? (
          <Lines data={flow} x="ago" xLabel="Seconds ago" formatX={(value) => String(-value)} series={[{ key: "decisions", name: "Decisions", color: "var(--series-1)" }]} />
        ) : (
          <p className="text-sm text-muted">Nothing has arrived since you opened this page. Run <code>make traffic</code> to send simulated customers.</p>
        )}
      </Section>
    </Page>
  );
}
