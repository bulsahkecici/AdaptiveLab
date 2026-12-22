import { useState } from "react";
import Button from "../components/Button";
import ErrorNote from "../components/ErrorNote";
import Page, { TableWrap } from "../components/Page";
import { post } from "../services/api";

export type Run = { algorithm: string; cumulative_reward: number; cumulative_pseudo_regret: number };

/** Runs each policy once under the same conditions, best first. */
export async function race(algorithms: string[], settings: object): Promise<Run[]> {
  const runs = [];
  for (const algorithm of algorithms) {
    const { results } = await post("/simulations", { algorithm, ...settings });
    runs.push({ algorithm, ...results });
  }
  return runs.sort((a, b) => a.cumulative_pseudo_regret - b.cumulative_pseudo_regret);
}

export function RaceTable({ rows }: { rows: Run[] }) {
  const worst = Math.max(...rows.map((row) => row.cumulative_pseudo_regret)) || 1;
  return (
    <TableWrap>
      <table>
        <thead><tr><th>Policy</th><th className="w-2/5 min-w-32">Regret, lower is better</th><th className="num"><span className="sr-only">Regret, number</span></th><th className="num">Total reward</th></tr></thead>
        <tbody>
          {rows.map((row) => (
            <tr key={row.algorithm}>
              <td><code>{row.algorithm}</code></td>
              <td><div aria-hidden className="h-2 rounded-r-sm" style={{ width: `${(row.cumulative_pseudo_regret / worst) * 100}%`, background: "var(--series-2)" }} /></td>
              <td className="num font-medium">{row.cumulative_pseudo_regret.toFixed(1)}</td>
              <td className="num">{row.cumulative_reward.toFixed(1)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </TableWrap>
  );
}

type Props = { title: string; lead: string; hint: string; algorithms: string[]; settings: object };

export function RacePage({ title, lead, hint, algorithms, settings }: Props) {
  const [rows, setRows] = useState<Run[]>([]);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState("");
  async function run() {
    setError("");
    setRunning(true);
    try {
      setRows(await race(algorithms, settings));
    } catch (err) {
      setError((err as Error).message);
    }
    setRunning(false);
  }
  return (
    <Page title={title} lead={lead} actions={<Button disabled={running} onClick={run}>{running ? "Running…" : "Run comparison"}</Button>}>
      <ErrorNote message={error} />
      {rows.length > 0 && <RaceTable rows={rows} />}
      {!error && <p className={`max-w-2xl text-muted ${rows.length ? "mt-4 text-sm" : ""}`}>{hint}</p>}
    </Page>
  );
}

export default function Comparison() {
  return (
    <RacePage
      title="Compare"
      lead="Four policies play the same 200 rounds with the same luck."
      hint="One run is only a first impression. The benchmark repeats this over many seeds."
      algorithms={["random", "ucb1", "thompson_bernoulli", "kl_ucb"]}
      settings={{ horizon: 200, seed: 11, n_arms: 5 }}
    />
  );
}
