import { useEffect, useRef, useState } from "react";
import Button from "../components/Button";
import ErrorNote from "../components/ErrorNote";
import { Select } from "../components/Field";
import Page, { TableWrap } from "../components/Page";
import Status from "../components/Status";
import { api, poll, post } from "../services/api";
import { decimals, sentence, words } from "../services/format";

const REWARDS = ["net_profit", "conversion"];
// The states in which a policy is not tied to an experiment.
const FREE = ["DRAFT", "VALIDATED", "REJECTED", "ROLLED_BACK", "RETIRED"];

function Evidence({ evaluation }: { evaluation: any }) {
  if (!evaluation) return <span className="text-muted">Not validated yet</span>;
  if (evaluation.error) return <span className="text-bad">{evaluation.error}</span>;
  const gain = evaluation.checks?.synthetic_validation?.gain_over_random;
  const guards = evaluation.checks?.guardrail_validation;
  return (
    <ul>
      {gain && <li>Gain over random offers: {decimals(gain[0])} per customer, 95% interval {decimals(gain[1])} to {decimals(gain[2])}</li>}
      {guards && <li className="text-muted">{guards.passed ? "Works" : "Fails"} with blocked offers and after a reload</li>}
    </ul>
  );
}

export default function Registry() {
  const [rows, setRows] = useState<any[] | null>(null);
  const [names, setNames] = useState<string[]>([]);
  const [name, setName] = useState("linucb");
  const [reward, setReward] = useState(REWARDS[0]);
  const [error, setError] = useState("");
  const latest = useRef(0);
  async function refresh() {
    const turn = ++latest.current;
    const policies = await api<any[]>("/policies");
    if (turn === latest.current) setRows(policies); // otherwise a newer request has replaced this one
  }
  useEffect(() => {
    refresh().catch((err) => setError(err.message));
    api<any>("/algorithms").then((body) => setNames(Object.keys(body.algorithms))).catch((err) => setError(err.message));
  }, []);
  async function act(action: () => Promise<unknown>) {
    setError("");
    try {
      await action();
    } catch (err) {
      setError((err as Error).message);
    }
    await refresh().catch(() => undefined);
  }
  async function validate(id: string) {
    await post(`/policies/${id}/validate`, { reward_type: reward });
    await refresh();
    await poll<any>(`/policies/${id}`, (row) => row.status !== "VALIDATING");
  }
  return (
    <Page title="Policies" lead="A policy has to beat random offers in the simulator before it may replace the one that serves an experiment.">
      <ErrorNote message={error} />
      <div className="mb-10 flex flex-wrap items-end gap-3 rounded bg-soft p-4">
        <div className="w-60 max-w-full">
          <Select label="Algorithm" value={name} onChange={(e) => setName(e.target.value)}>
            {names.map((item) => <option key={item}>{item}</option>)}
          </Select>
        </div>
        <Button onClick={() => act(() => post("/policies", { name }))}>Register policy</Button>
        <div className="w-44 sm:ml-auto">
          <Select label="Validate for" value={reward} onChange={(e) => setReward(e.target.value)}>
            {REWARDS.map((item) => <option key={item} value={item}>{sentence(item)}</option>)}
          </Select>
        </div>
      </div>
      {rows?.length === 0 && <p className="text-muted">No policies yet. Register one, then validate it. That takes a few seconds, longer for the neural policies.</p>}
      {rows && rows.length > 0 && (
        <TableWrap>
          <table>
            <thead><tr><th>Policy</th><th>Status</th><th>Checked for</th><th>Evidence</th><th><span className="sr-only">Actions</span></th></tr></thead>
            <tbody>
              {rows.map((row) => (
                <tr key={row.id} data-policy={row.id}>
                  <td><code>{row.name}</code></td>
                  <td><Status state={row.status} /></td>
                  <td className="whitespace-nowrap">{row.evaluation?.reward_type ? words(row.evaluation.reward_type) : "–"}</td>
                  <td className="min-w-64"><Evidence evaluation={row.evaluation} /></td>
                  <td className="text-right">{FREE.includes(row.status) && <Button quiet onClick={() => act(() => validate(row.id))}>Validate</Button>}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </TableWrap>
      )}
    </Page>
  );
}
