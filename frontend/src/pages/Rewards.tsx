import { useEffect, useState } from "react";
import ErrorNote from "../components/ErrorNote";
import Figures from "../components/Figures";
import Page, { Section, TableWrap } from "../components/Page";
import { api } from "../services/api";
import { count, percent, sentence } from "../services/format";

const UNIT = ["conversion", "ctr", "retention"];

export default function Rewards() {
  const [data, setData] = useState<any>(null);
  const [error, setError] = useState("");
  useEffect(() => {
    Promise.all([api<any>("/monitoring/metrics"), api<any>("/monitoring/drift")])
      .then(([metrics, drift]) => setData({ metrics, rows: drift.experiments }))
      .catch((err) => setError(err.message));
  }, []);
  const recent = (row: any) => {
    const value = row.series.at(-1)?.rolling_mean;
    if (value === undefined) return "Not enough yet";
    return UNIT.includes(row.reward_type) ? percent(value, 1) : value.toFixed(2);
  };
  return (
    <Page title="Rewards" lead="What the served offers earned. An offer without an outcome stays waiting and never counts as zero.">
      <ErrorNote message={error} />
      <Figures
        items={[
          { label: "Outcomes received", value: data ? count(data.metrics.total_rewards) : "…" },
          { label: "Waiting for an outcome", value: data ? count(data.metrics.pending_rewards) : "…" },
          { label: "Sum of all rewards", value: data ? data.metrics.reward_sum.toFixed(2) : "…", note: "adds up sales and money" },
        ]}
      />
      {data?.rows.length > 0 && (
        <Section title="By experiment">
          <TableWrap>
            <table>
              <thead><tr><th>Experiment</th><th>Policy</th><th>Learns from</th><th className="num">Outcomes</th><th className="num">Recent mean reward</th></tr></thead>
              <tbody>
                {data.rows.map((row: any) => (
                  <tr key={row.experiment_id}>
                    <td className="name">{row.name}</td>
                    <td><code>{row.policy_name}</code></td>
                    <td>{sentence(row.reward_type)}</td>
                    <td className="num">{count(row.rewards_seen)}</td>
                    <td className="num">{recent(row)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </TableWrap>
        </Section>
      )}
    </Page>
  );
}
