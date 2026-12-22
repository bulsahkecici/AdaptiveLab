import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { Bars, Lines } from "../components/charts";
import ErrorNote from "../components/ErrorNote";
import Figures from "../components/Figures";
import Page, { Section, TableWrap } from "../components/Page";
import Status from "../components/Status";
import { api } from "../services/api";
import { count, OFFERS, percent, sentence } from "../services/format";

const BREACHES: Record<string, string> = {
  kill_switch: "The kill switch is on. Every customer gets the fallback offer.",
  budget: "The offer budget is nearly used up. Offers that no longer fit are replaced by the fallback.",
  exploration: "Policies explore less than the limit allows.",
  conversion: "An experiment converts clearly below its limit and has been stopped.",
  net_profit: "An experiment earns clearly less than its limit and has been stopped.",
  latency: "Decisions are too slow. All experiments have been stopped.",
};

/** Share of all decisions that went to each offer, summed over customer segments. */
function offerShares(audit: any) {
  const segments: any[] = Object.values(audit.segments);
  const total = segments.reduce((sum, row) => sum + row.n, 0);
  return OFFERS.map(({ id, name, color }) => {
    const share = total ? segments.reduce((sum, row) => sum + row.n * (row.exposure[id] ?? 0), 0) / total : 0;
    return { name, color, share, text: percent(share) };
  });
}

export default function Overview() {
  const [data, setData] = useState<any>(null);
  const [error, setError] = useState("");
  useEffect(() => {
    Promise.all([api<any>("/overview"), api<any[]>("/experiments"), api<any>("/monitoring/drift"), api<any>("/fairness/audit")])
      .then(([metrics, experiments, drift, audit]) => setData({ metrics, experiments, drift, audit }))
      .catch((err) => setError(err.message));
  }, []);
  if (!data) return <Page title="Overview">{error ? <ErrorNote message={error} /> : <p className="text-muted">Loading…</p>}</Page>;

  const { metrics, experiments, drift, audit } = data;
  const latest = drift.experiments[0];
  const drops = drift.experiments.filter((row: any) => row.state === "drift_drop");
  const notices: [string, string, string][] = [
    ...metrics.guardrails.breaches.map((name: string) => [BREACHES[name] ?? sentence(name), "/guardrails", "Open safety"]),
    ...drops.map((row: any) => [`The reward of “${row.name}” (${row.policy_name}) has dropped.`, "/monitoring", "See the alarm"]),
  ];
  return (
    <Page title="Overview" lead="What the running experiments are doing, and whether anything needs you.">
      {notices.length > 0 && (
        <ul className="mb-8 divide-y divide-line rounded border border-warn">
          {notices.map(([text, to, label]) => (
            <li key={text} className="flex flex-wrap items-baseline justify-between gap-x-6 gap-y-1 px-4 py-2.5 text-sm">
              <span>{text}</span>
              <Link className="font-semibold text-accent underline underline-offset-4" to={to}>{label}</Link>
            </li>
          ))}
        </ul>
      )}
      <Figures
        items={[
          { label: "Running experiments", value: metrics.active_experiments, note: `of ${experiments.length}` },
          { label: "Decisions served", value: count(metrics.total_decisions) },
          { label: "Outcomes received", value: count(metrics.total_rewards), note: `${count(metrics.pending_rewards)} still waiting` },
          { label: "Served to explore", value: percent(metrics.exploration_rate) },
          metrics.guardrails.p95_latency_ms ? { label: "Decision time", value: `${metrics.guardrails.p95_latency_ms.toFixed(1)} ms`, note: "95% are faster" } : { label: "Decision time", value: "–" },
        ]}
      />
      <div className="mb-12 grid gap-x-12 gap-y-10 lg:grid-cols-[minmax(0,1.9fr)_minmax(0,1fr)]">
        <Section title="Reward over time" note={latest ? `“${latest.name}” with ${latest.policy_name}. Mean ${sentence(latest.reward_type).toLowerCase()} of the last ${latest.window} outcomes.` : undefined}>
          {latest?.series.length ? (
            <Lines
              data={latest.series} x="t" xLabel="Outcome" formatY={(value) => String(Number(value.toFixed(2)))}
              series={[{ key: "rolling_mean", name: "Mean reward", color: "var(--series-1)" }]}
              marks={latest.alarms.map((alarm: any) => ({ x: alarm.t, label: alarm.direction }))}
            />
          ) : (
            <p className="text-sm text-muted">The line starts after 50 outcomes. Run <code>make traffic</code> to send simulated customers.</p>
          )}
        </Section>
        <Section title="Offers served" note="Share of all decisions.">
          {metrics.total_decisions ? <Bars rows={offerShares(audit)} /> : <p className="text-sm text-muted">No offer has been served yet.</p>}
        </Section>
      </div>
      <Section title="Experiments">
        {experiments.length === 0 ? (
          <p className="text-sm text-muted">There are none yet. <Link className="font-semibold text-accent underline underline-offset-4" to="/experiments">Create the first one</Link></p>
        ) : (
          <TableWrap>
            <table>
              <thead><tr><th>Name</th><th>Policy</th><th className="hidden sm:table-cell">Learns from</th><th>Status</th></tr></thead>
              <tbody>
                {[...experiments].reverse().slice(0, 8).map((row: any) => (
                  <tr key={row.id}>
                    <td className="name">{row.name}</td>
                    <td><code>{row.policy_name}</code></td>
                    <td className="hidden sm:table-cell">{sentence(row.reward_type)}</td>
                    <td><Status state={row.status} /></td>
                  </tr>
                ))}
              </tbody>
            </table>
          </TableWrap>
        )}
      </Section>
    </Page>
  );
}
