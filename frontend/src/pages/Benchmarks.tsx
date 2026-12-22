import { useState } from "react";
import Button from "../components/Button";
import ErrorNote from "../components/ErrorNote";
import Page, { Section, TableWrap } from "../components/Page";
import Status from "../components/Status";
import { api } from "../services/api";

export default function Benchmarks() {
  const [result, setResult] = useState<any>(null);
  const [status, setStatus] = useState("");
  const [error, setError] = useState("");
  const [running, setRunning] = useState(false);
  async function run() {
    setError("");
    setResult(null);
    setRunning(true);
    try {
      await runJob();
    } catch (err) {
      setError((err as Error).message);
    }
    setRunning(false);
  }
  async function runJob() {
    const queued = await api<any>("/evaluation/benchmark", {
      method: "POST",
      body: JSON.stringify({ scenarios: ["S1", "S4"], horizon: 150, seeds: [11, 23, 37, 41, 53] }),
    });
    setStatus(queued.status);
    for (let attempt = 0; attempt < 40; attempt += 1) {
      const current = await api<any>(`/evaluation/benchmark/${queued.id}`);
      setStatus(current.status);
      if (current.status === "failed") throw new Error(current.results.error);
      if (current.status === "completed") {
        setResult(current.results);
        return;
      }
      await new Promise((resolve) => setTimeout(resolve, 500));
    }
    throw new Error("The job is still running. Try again later.");
  }
  const scenarios: string[] = [...new Set<string>((result?.rows ?? []).map((row: any) => row.scenario))];
  return (
    <Page
      title="Benchmarks"
      lead="A small race on two scenarios with five seeds. The published results use 14 scenarios and 50 seeds."
      actions={<Button disabled={running} onClick={run}>Run benchmark</Button>}
    >
      <ErrorNote message={error} />
      {!status && !error && <p className="text-muted">Regret is what a policy lost by not always picking the best option. Lower is better.</p>}
      {status && <p className="mb-6 flex items-center gap-2 text-sm">Job status: <Status state={status} /></p>}
      <div className="grid gap-12">
        {scenarios.map((scenario) => {
          const rows = result.rows.filter((row: any) => row.scenario === scenario).sort((a: any, b: any) => a.mean_regret - b.mean_regret);
          const worst = rows.at(-1).mean_regret || 1;
          return (
            <Section key={scenario} title={rows[0].label} note={`Scenario ${scenario}, sorted by regret. Lower is better.`}>
              <TableWrap>
                <table>
                  <thead><tr><th>Policy</th><th className="w-1/3 min-w-32">Mean regret</th><th className="num"><span className="sr-only">Mean regret, number</span></th><th className="num">95% interval</th><th className="num">Mean reward</th></tr></thead>
                  <tbody>
                    {rows.map((row: any) => (
                      <tr key={row.policy}>
                        <td><code>{row.policy}</code></td>
                        <td><div aria-hidden className="h-2 rounded-r-sm" style={{ width: `${(row.mean_regret / worst) * 100}%`, background: "var(--series-2)" }} /></td>
                        <td className="num font-medium">{row.mean_regret.toFixed(1)}</td>
                        <td className="num">{row.regret_ci_low.toFixed(1)} to {row.regret_ci_high.toFixed(1)}</td>
                        <td className="num">{row.mean_reward.toFixed(1)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </TableWrap>
            </Section>
          );
        })}
      </div>
    </Page>
  );
}
