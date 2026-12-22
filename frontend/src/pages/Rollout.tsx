import { useEffect, useRef, useState } from "react";
import Button from "../components/Button";
import ErrorNote from "../components/ErrorNote";
import { Select } from "../components/Field";
import Page, { Section } from "../components/Page";
import Status from "../components/Status";
import { api, poll, post } from "../services/api";
import { count, decimals, sentence, words } from "../services/format";

// Share of customers the new policy serves in each stage.
const STAGES: [string, string, number, string][] = [
  ["shadow", "Shadow", 0, "Decides for everyone, serves no one"],
  ["canary", "Canary", 0.1, "Serves 10% of customers"],
  ["ramp", "Ramp", 0.5, "Serves half of the customers"],
  ["completed", "Completed", 1, "Serves everyone"],
];

function Live({ rollout, act }: { rollout: any; act: (action: string) => void }) {
  const { gate } = rollout;
  const difference = gate.measured.difference;
  const active = rollout.stage !== "completed" && rollout.stage !== "rolled_back";
  const reached = STAGES.findIndex(([name]) => name === rollout.stage);
  return (
    <section className="mb-12 border-t border-ink pt-5">
      <h3 className="text-[17px]">{rollout.candidate} replacing {rollout.champion}</h3>
      {rollout.stage === "rolled_back" ? (
        <p className="mt-2 font-medium text-bad">Rolled back: {rollout.reason}</p>
      ) : (
        <ol className="mt-5 grid gap-5 sm:grid-cols-4 sm:gap-3">
          {STAGES.map(([name, label, share, text], i) => (
            <li key={name} aria-current={name === rollout.stage ? "step" : undefined} className={i > reached ? "text-muted" : ""}>
              <div className={`h-3 border ${i > reached ? "border-line" : "border-[color:var(--series-1)]"}`}>
                <div className={`h-full ${i > reached ? "bg-line" : "bg-[color:var(--series-1)]"}`} style={{ width: `${share * 100}%` }} />
              </div>
              <div className={`mt-2 ${name === rollout.stage ? "font-bold" : "font-medium"}`}>{label}{name === rollout.stage && active && " (now)"}</div>
              <div className="text-sm text-muted">{text}</div>
            </li>
          ))}
        </ol>
      )}
      <dl className="mt-6 grid max-w-2xl grid-cols-[auto_minmax(0,1fr)] gap-x-6 gap-y-1.5 text-sm">
        <dt className="text-muted">Outcomes in this stage</dt>
        <dd>{count(gate.measured.candidate_outcomes)} new policy, {count(gate.measured.champion_outcomes)} current policy</dd>
        {difference && (
          <>
            <dt className="text-muted">New minus current reward</dt>
            <dd>{decimals(difference[0])}, interval {decimals(difference[1])} to {decimals(difference[2])}</dd>
          </>
        )}
        {active && (
          <>
            <dt className="text-muted">Next stage</dt>
            <dd>{gate.passed ? "Ready" : `Waiting: ${gate.blockers.join("; ")}`}</dd>
          </>
        )}
      </dl>
      <div className="mt-5 flex gap-2">
        {active && <Button onClick={() => act("advance")}>Next stage</Button>}
        {rollout.stage !== "rolled_back" && <Button danger onClick={() => act("rollback")}>Roll back</Button>}
      </div>
    </section>
  );
}

function detail(stage: any): string {
  if (stage.reason) return stage.reason;
  if (stage.gain_over_random) return `gain over random ${decimals(stage.gain_over_random[0])} per customer`;
  if (stage.customers_until_70_percent_drop_was_noticed) return `a 70% drop in sales was noticed after ${stage.customers_until_70_percent_drop_was_noticed} customers`;
  if (stage.customers) return `${stage.customers.toLocaleString("en")} customers`;
  return "";
}

function Rehearsal() {
  const [candidate, setCandidate] = useState("linucb");
  const [result, setResult] = useState<any>(null);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState("");
  async function run() {
    setError("");
    setRunning(true);
    setResult(null);
    try {
      const job = await post("/rollout/simulate", { candidate });
      const state = await poll<any>(`/simulations/${job.id}`, (row) => row.status !== "queued");
      const body = await api<any>(`/simulations/${job.id}/results`);
      if (state.status === "failed") throw new Error(body.error);
      setResult(body);
    } catch (err) {
      setError((err as Error).message);
    }
    setRunning(false);
  }
  return (
    <Section title="Rehearse with simulated customers" note="Runs every stage in the simulator, against linucb_epsilon. No experiment is touched.">
      <div className="mb-5 flex flex-wrap items-end gap-3">
        <div className="w-60">
          <Select label="New policy" value={candidate} onChange={(e) => setCandidate(e.target.value)}>
            {["linucb", "linear_thompson", "contextual_softmax", "random"].map((item) => <option key={item}>{item}</option>)}
          </Select>
        </div>
        <Button quiet disabled={running} onClick={run}>{running ? "Running…" : "Run rehearsal"}</Button>
      </div>
      <ErrorNote message={error} />
      {result && (
        <ol className="max-w-3xl border-t border-line text-sm">
          {result.stages.map((stage: any) => (
            <li key={stage.name} className="grid gap-x-6 border-b border-line py-2 sm:grid-cols-[13rem_8rem_minmax(0,1fr)]">
              <span className="font-medium">{sentence(stage.name)}</span>
              <Status state={stage.status} label={words(stage.status)} />
              <span className="text-muted">{detail(stage)}</span>
            </li>
          ))}
        </ol>
      )}
    </Section>
  );
}

export default function Rollout() {
  const [experiments, setExperiments] = useState<any[]>([]);
  const [policies, setPolicies] = useState<any[]>([]);
  const [experiment, setExperiment] = useState("");
  const [policy, setPolicy] = useState("");
  const [loaded, setRollout] = useState<any>(null);
  const [error, setError] = useState("");
  const fail = (err: unknown) => setError((err as Error).message);
  const latest = useRef(0);
  async function refresh(id: string) {
    const turn = ++latest.current;
    const [all, current] = await Promise.all([api<any[]>("/policies"), id ? api(`/experiments/${id}/rollout`) : null]);
    if (turn !== latest.current) return; // a newer request or action has replaced this one
    setPolicies(all.filter((row) => row.status === "VALIDATED"));
    setRollout(current);
  }
  useEffect(() => {
    api<any[]>("/experiments")
      .then((rows) => {
        const running = rows.filter((row) => row.status === "running").reverse();
        setExperiments(running);
        // Keep a choice made while this request was on its way.
        setExperiment((current) => (running.some((row) => row.id === current) ? current : running[0]?.id ?? ""));
      })
      .catch(fail);
  }, []);
  useEffect(() => {
    refresh(experiment).catch(fail);
  }, [experiment]);
  async function act(path: string, body?: unknown) {
    setError("");
    latest.current++;
    try {
      setRollout(await post(`/experiments/${experiment}/rollout${path}`, body));
    } catch (err) {
      fail(err);
      return;
    }
    await refresh(experiment).catch(fail);
  }
  const rollout = loaded?.experiment_id === experiment ? loaded : null; // a late answer may be about another experiment
  const free = !rollout || rollout.stage === "completed" || rollout.stage === "rolled_back";
  const chosen = policies.some((row) => row.id === policy) ? policy : policies[0]?.id;
  return (
    <Page title="Rollout" lead="Replace the policy of a running experiment step by step. A new policy that does clearly worse is rolled back on its own.">
      <ErrorNote message={error} />
      <div className="mb-10 flex flex-wrap items-end gap-3 rounded bg-soft p-4">
        <div className="w-80 max-w-full">
          <Select label="Experiment" value={experiment} onChange={(e) => setExperiment(e.target.value)}>
            {experiments.length === 0 && <option value="">No running experiment</option>}
            {experiments.map((row) => <option key={row.id} value={row.id}>{row.name} ({row.policy_name})</option>)}
          </Select>
        </div>
        {free && (
          <>
            <div className="w-80 max-w-full">
              <Select label="Validated policy" value={chosen ?? ""} onChange={(e) => setPolicy(e.target.value)}>
                {policies.length === 0 && <option value="">No validated policy</option>}
                {policies.map((row) => <option key={row.id} value={row.id}>{row.name} for {words(row.evaluation.reward_type)}</option>)}
              </Select>
            </div>
            <Button disabled={!experiment || !chosen} onClick={() => act("", { policy_id: chosen })}>Start rollout</Button>
          </>
        )}
        <Button quiet className="sm:ml-auto" disabled={!experiment} onClick={() => refresh(experiment).catch(fail)}>Refresh</Button>
      </div>
      {rollout && <Live rollout={rollout} act={(action) => act(`/${action}`)} />}
      <Rehearsal />
    </Page>
  );
}
