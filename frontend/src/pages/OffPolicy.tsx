import { useState } from "react";
import Button from "../components/Button";
import ErrorNote from "../components/ErrorNote";
import Figures from "../components/Figures";
import Page, { Section, TableWrap } from "../components/Page";
import { api } from "../services/api";
import { percent } from "../services/format";

const ESTIMATORS = [
  ["dm", "Direct method"],
  ["ips", "Inverse propensity (IPS)"],
  ["snips", "Self-normalised IPS"],
  ["dr", "Doubly robust"],
  ["switch_dr", "Switch doubly robust"],
] as const;

const signed = (value: number) => {
  const text = Math.abs(value).toFixed(3);
  return Number(text) === 0 ? text : `${value > 0 ? "+" : "−"}${text}`;
};

export default function OffPolicy() {
  const [result, setResult] = useState<any>(null);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState("");
  async function run() {
    setError("");
    setRunning(true);
    try {
      setResult(await api("/evaluation/off-policy", { method: "POST", body: JSON.stringify({ n: 2000, clip: 20 }) }));
    } catch (err) {
      setError((err as Error).message);
    }
    setRunning(false);
  }
  const ends: number[] = result ? [result.true_value, ...ESTIMATORS.flatMap(([key]) => result.intervals[key])] : [];
  const low = Math.min(...ends), span = Math.max(...ends) - low || 1;
  const at = (value: number) => `${((value - low) / span) * 96 + 2}%`;
  return (
    <Page
      title="Off-policy evaluation"
      lead="Five methods estimate the reward of a new policy from another policy's log. The simulator supplies the true value."
      actions={<Button disabled={running} onClick={run}>{running ? "Running…" : "Run evaluation"}</Button>}
    >
      <ErrorNote message={error} />
      {!result && !error && <p className="text-muted">The run logs 2,000 simulated customers and scores a second policy on them.</p>}
      {result && (
        <>
          <Figures
            items={[
              { label: "True value", value: result.true_value.toFixed(3), note: "from the simulator" },
              { label: "Useful share of the log", value: percent(result.diagnostics.ess_ratio), note: "effective sample size" },
              { label: "Choices covered by the log", value: percent(result.diagnostics.support_rate) },
            ]}
          />
          <Section title="Estimates" note="Dots with 95% intervals. The dashed line is the true value.">
            <TableWrap>
              <table>
                <thead><tr><th>Method</th><th className="w-2/5 min-w-48">Compared with the truth</th><th className="num">Estimate</th><th className="num">95% interval</th><th className="num">Error</th></tr></thead>
                <tbody>
                  {ESTIMATORS.map(([key, label]) => {
                    const [from, to] = result.intervals[key];
                    return (
                      <tr key={key}>
                        <td className="font-medium">{label}</td>
                        <td>
                          <div className="relative h-5" aria-hidden>
                            <div className="absolute -inset-y-2.5 border-l border-dashed border-muted" style={{ left: at(result.true_value) }} />
                            <div className="absolute top-1/2 h-0.5 -translate-y-1/2" style={{ left: at(from), width: `${((to - from) / span) * 96}%`, background: "var(--series-1)" }} />
                            <div className="absolute top-1/2 h-2.5 w-2.5 -translate-x-1/2 -translate-y-1/2 rounded-full" style={{ left: at(result[key]), background: "var(--series-1)" }} />
                          </div>
                        </td>
                        <td className="num">{result[key].toFixed(3)}</td>
                        <td className="num">{from.toFixed(3)} to {to.toFixed(3)}</td>
                        <td className="num">{signed(result[key] - result.true_value)}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </TableWrap>
            <p className="mt-4 max-w-2xl text-sm text-muted">{result.ground_truth_note}</p>
          </Section>
        </>
      )}
    </Page>
  );
}
