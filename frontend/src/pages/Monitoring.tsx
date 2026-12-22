import { useEffect, useState } from "react";
import { Lines } from "../components/charts";
import ErrorNote from "../components/ErrorNote";
import { Select } from "../components/Field";
import Figures from "../components/Figures";
import Page, { Section, TableWrap } from "../components/Page";
import { api } from "../services/api";
import { count, sentence } from "../services/format";

type Alarm = { t: number; direction: "rise" | "drop"; statistic: number };
type Report = {
  experiment_id: string;
  name: string;
  policy_name: string;
  reward_type: string;
  state: string;
  rewards_seen: number;
  warming_up: boolean;
  warmup: number;
  statistic: number;
  threshold: number;
  window: number;
  alarms: Alarm[];
  series: { t: number; rolling_mean: number }[];
};
type Drift = { detected: boolean; experiments: Report[]; note: string };

const STATES: Record<string, string> = {
  warming_up: "Learning baseline",
  stable: "Stable",
  drift_drop: "Reward dropped",
  drift_rise: "Reward rose",
};

export default function Monitoring() {
  const [drift, setDrift] = useState<Drift | null>(null);
  const [selected, setSelected] = useState("");
  const [error, setError] = useState("");
  useEffect(() => {
    const load = () =>
      api<Drift>("/monitoring/drift")
        .then((data) => {
          setDrift(data);
          setError("");
        })
        .catch((err) => setError(err.message));
    load();
    const timer = setInterval(load, 3000);
    return () => clearInterval(timer);
  }, []);

  const reports = drift?.experiments ?? [];
  const report = reports.find((row) => row.experiment_id === selected) ?? reports[0];
  return (
    <Page title="Drift alarms" lead="Watches the reward of every experiment and marks the moment it changes for good.">
      <ErrorNote message={error} />
      {drift && !report && (
        <p className="max-w-xl">
          No rewards have arrived yet. Run <code>make traffic</code> to send simulated customers through the API.
        </p>
      )}
      {report && (
        <>
          <div className="mb-6 max-w-md">
            <Select label="Experiment" value={report.experiment_id} onChange={(event) => setSelected(event.target.value)}>
              {reports.map((row) => (
                <option key={row.experiment_id} value={row.experiment_id}>
                  {row.name}, {row.policy_name}, {sentence(row.reward_type).toLowerCase()}
                </option>
              ))}
            </Select>
          </div>
          <Figures
            items={[
              { label: "Status", value: <span className={report.state === "drift_drop" ? "text-bad" : ""}>{STATES[report.state] ?? report.state}</span> },
              { label: "Outcomes checked", value: count(report.rewards_seen) },
              { label: "Evidence of a change", value: report.warming_up ? "–" : report.statistic.toFixed(1), note: report.warming_up ? "waiting for the baseline" : `${report.alarms.length ? "since the last alarm, " : ""}alarm above ${report.threshold}` },
              { label: "Alarms", value: report.alarms.length },
            ]}
          />
          {report.series.length > 0 && (
            <Section title="Mean reward" note={`Over the last ${report.window} outcomes. Dashed lines mark alarms.`} className="mb-10">
              <Lines
                data={report.series} x="t" xLabel="Outcome" height={320} formatY={(value) => String(Number(value.toFixed(3)))}
                series={[{ key: "rolling_mean", name: "Mean reward", color: "var(--series-1)" }]}
                marks={report.alarms.map((alarm) => ({ x: alarm.t, label: alarm.direction }))}
              />
            </Section>
          )}
          {report.alarms.length > 0 && (
            <Section title="Alarms" note={drift?.note} className="max-w-xl">
              <TableWrap>
                <table>
                  <thead><tr><th>Direction</th><th className="num">At outcome</th><th className="num">Evidence</th></tr></thead>
                  <tbody>
                    {report.alarms.map((alarm) => (
                      <tr key={alarm.t}>
                        <td>{sentence(alarm.direction)}</td>
                        <td className="num">{alarm.t}</td>
                        <td className="num">{alarm.statistic.toFixed(1)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </TableWrap>
            </Section>
          )}
        </>
      )}
    </Page>
  );
}
