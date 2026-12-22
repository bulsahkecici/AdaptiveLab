import { FormEvent, useEffect, useState } from "react";
import Button from "../components/Button";
import ErrorNote from "../components/ErrorNote";
import { Input, Select } from "../components/Field";
import Page, { TableWrap } from "../components/Page";
import Status from "../components/Status";
import { api, post } from "../services/api";
import { sentence } from "../services/format";

type Experiment = { id: string; name: string; status: string; policy_name: string; reward_type: string };

const REWARDS = ["net_profit", "conversion", "revenue", "gross_profit"];
// What can be done next in each state.
const ACTIONS: Record<string, string[]> = { draft: ["start"], running: ["pause", "stop"], paused: ["start", "stop"], stopped: ["start"] };

export default function Experiments() {
  const [rows, setRows] = useState<Experiment[] | null>(null);
  const [algorithms, setAlgorithms] = useState<Record<string, { unit_rewards?: boolean }>>({ linucb_epsilon: {} });
  const [name, setName] = useState("Offer experiment");
  const [policy, setPolicy] = useState("linucb_epsilon");
  const [rewardType, setRewardType] = useState("net_profit");
  const [error, setError] = useState("");
  const refresh = async () => setRows(await api<Experiment[]>("/experiments"));
  useEffect(() => {
    Promise.all([refresh(), api<any>("/algorithms").then((body) => setAlgorithms(body.algorithms))]).catch((err) => setError(err.message));
  }, []);
  async function act(action: () => Promise<unknown>) {
    setError("");
    try {
      await action();
      await refresh();
    } catch (err) {
      setError((err as Error).message);
    }
  }
  function create(event: FormEvent) {
    event.preventDefault();
    act(() => post("/experiments", { name, policy_name: chosen, reward_type: rewardType }));
  }
  // Some policies assume a reward between 0 and 1, so they cannot learn from money.
  const usable = Object.keys(algorithms).filter((item) => rewardType === "conversion" || !algorithms[item].unit_rewards);
  const chosen = usable.includes(policy) ? policy : usable[0];
  return (
    <Page title="Experiments" lead="Each experiment lets one policy choose offers and learn from one kind of reward.">
      <ErrorNote message={error} />
      <form className="mb-10 grid items-end gap-3 rounded bg-soft p-4 sm:grid-cols-2 lg:grid-cols-[1.4fr_1fr_1fr_auto]" onSubmit={create}>
        <Input label="Name" required maxLength={200} value={name} onChange={(e) => setName(e.target.value)} />
        <Select label="Learns from" value={rewardType} onChange={(e) => setRewardType(e.target.value)}>
          {REWARDS.map((item) => <option key={item} value={item}>{sentence(item)}</option>)}
        </Select>
        <Select label="Policy" value={chosen} onChange={(e) => setPolicy(e.target.value)}>
          {usable.map((item) => <option key={item}>{item}</option>)}
        </Select>
        <Button type="submit">Create experiment</Button>
      </form>
      {rows?.length === 0 && <p className="text-muted">No experiments yet. Create one above, then start it.</p>}
      {rows && rows.length > 0 && (
        <TableWrap>
          <table>
            <thead><tr><th>Name</th><th className="hidden sm:table-cell">Policy</th><th className="hidden sm:table-cell">Learns from</th><th>Status</th><th><span className="sr-only">Actions</span></th></tr></thead>
            <tbody>
              {[...rows].reverse().map((row) => (
                <tr key={row.id}>
                  <td className="name"><div>{row.name}</div><div className="text-[13px] font-normal text-muted">{row.id}</div><div className="text-[13px] sm:hidden"><code>{row.policy_name}</code></div></td>
                  <td className="hidden sm:table-cell"><code>{row.policy_name}</code></td>
                  <td className="hidden sm:table-cell">{sentence(row.reward_type)}</td>
                  <td><Status state={row.status} /></td>
                  <td>
                    <div className="flex flex-wrap justify-end gap-2">
                      {(ACTIONS[row.status] ?? []).map((action) => (
                        <Button key={action} quiet onClick={() => act(() => post(`/experiments/${row.id}/${action}`))}>{sentence(action)}</Button>
                      ))}
                    </div>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </TableWrap>
      )}
    </Page>
  );
}
