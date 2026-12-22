import { FormEvent, useState } from "react";
import Button from "../components/Button";
import { Bars, Lines } from "../components/charts";
import ErrorNote from "../components/ErrorNote";
import { Input, Select } from "../components/Field";
import Figures from "../components/Figures";
import Page, { Section } from "../components/Page";
import { api } from "../services/api";
import { count, offerName, OFFERS, percent } from "../services/format";

const ALGORITHMS = ["random", "epsilon_greedy", "ucb1", "thompson_bernoulli", "kl_ucb", "sliding_window_ucb", "linucb", "linucb_epsilon", "last_layer_neural_ucb"];
const ENVIRONMENTS = { bernoulli: "Fixed success rates", contextual: "Depends on the customer", ecommerce: "Shop offers", budget: "Limited budget" };

/** Evenly spaced from 20%. Many options move closer together, so that none passes 90%. */
const successRates = (n: number) => Array.from({ length: Math.min(n, 20) }, (_, index) => 0.2 + index * Math.min(0.08, 0.7 / (n - 1)));

export default function Laboratory() {
  const [algorithm, setAlgorithm] = useState("thompson_bernoulli");
  const [horizon, setHorizon] = useState(250);
  const [nArms, setNArms] = useState(5);
  const [epsilon, setEpsilon] = useState(0.1);
  const [alpha, setAlpha] = useState(0.8);
  const [alpha0, setAlpha0] = useState(1);
  const [beta0, setBeta0] = useState(1);
  const [seed, setSeed] = useState(7);
  const [environment, setEnvironment] = useState("bernoulli");
  const [drift, setDrift] = useState("stationary");
  const [budget, setBudget] = useState(100);
  const [result, setResult] = useState<any>(null);
  const [error, setError] = useState("");
  const [running, setRunning] = useState(false);

  async function run(event: FormEvent) {
    event.preventDefault();
    setError("");
    setRunning(true);
    try {
      const response = await api<any>("/simulations", {
        method: "POST",
        body: JSON.stringify({
          algorithm,
          horizon,
          epsilon,
          alpha,
          alpha0,
          beta0,
          seed,
          n_arms: nArms,
          environment,
          drift,
          budget: environment === "budget" ? budget : null,
          contextual: environment === "contextual",
          means: successRates(nArms),
        }),
      });
      setResult(response.results);
    } catch (err) {
      setResult(null);
      setError((err as Error).message);
    }
    setRunning(false);
  }

  const number = (label: string, value: number, set: (value: number) => void, step = "1") => (
    <Input label={label} type="number" step={step} value={value} onChange={(e) => set(Number(e.target.value))} />
  );
  const armName = (index: number) => (environment === "ecommerce" ? offerName(OFFERS[index]?.id ?? "") : `Option ${index + 1}`);
  const curve = (result?.cumulative_reward_curve ?? []).map((reward: number, index: number) => ({ t: index + 1, reward, regret: result.cumulative_regret_curve[index] }));
  return (
    <Page title="Lab" lead="Run one policy in the simulator and watch it learn. Nothing here touches a live experiment.">
      <div className="grid gap-x-12 gap-y-8 lg:grid-cols-[17rem_minmax(0,1fr)]">
        <form className="grid content-start gap-3 self-start rounded bg-soft p-4" onSubmit={run}>
          <Select label="Policy" value={algorithm} onChange={(e) => setAlgorithm(e.target.value)}>
            {ALGORITHMS.map((name) => <option key={name}>{name}</option>)}
          </Select>
          <Select label="Situation" value={environment} onChange={(e) => setEnvironment(e.target.value)}>
            {Object.entries(ENVIRONMENTS).map(([name, label]) => <option key={name} value={name}>{label}</option>)}
          </Select>
          {environment === "bernoulli" && (
            <Select label="Change over time" value={drift} onChange={(e) => setDrift(e.target.value)}>
              <option value="stationary">None</option>
              <option value="abrupt">Sudden, halfway through</option>
            </Select>
          )}
          <div className="grid grid-cols-2 gap-3">
            {number("Rounds", horizon, setHorizon)}
            {environment !== "ecommerce" && number("Options", nArms, setNArms)}
            {number("Seed", seed, setSeed)}
            {environment === "budget" && number("Budget", budget, setBudget)}
            {algorithm.includes("epsilon") && number("Epsilon", epsilon, setEpsilon, "0.01")}
            {algorithm.includes("linucb") && number("Alpha", alpha, setAlpha, "0.1")}
            {algorithm === "thompson_bernoulli" && number("Prior successes", alpha0, setAlpha0, "0.1")}
            {algorithm === "thompson_bernoulli" && number("Prior failures", beta0, setBeta0, "0.1")}
          </div>
          {environment === "budget" && <p className="text-sm text-muted">Option 1 is free. Every other option costs 1 per round.</p>}
          <Button type="submit" className="mt-1" disabled={running}>{running ? "Running…" : "Run simulation"}</Button>
        </form>
        <div className="min-w-0">
          <ErrorNote message={error} />
          {!result && !error && <p className="text-muted">Choose a policy and run it. Then try <code>random</code> with the same seed to see what learning is worth.</p>}
          {result && (
            <>
              <Figures
                items={[
                  { label: "Total reward", value: result.cumulative_reward.toFixed(1) },
                  { label: "Regret", value: result.cumulative_pseudo_regret.toFixed(1), note: "lower is better" },
                  { label: "Rounds played", value: count(result.horizon), note: result.stopped_early ? "the budget ran out" : undefined },
                ]}
              />
              <Section title="Reward and regret" note="Added up round by round. Regret flattens once the policy has found the best option." className="mb-10">
                <Lines
                  data={curve} x="t" xLabel="Round" formatY={(value) => String(Number(value.toFixed(1)))}
                  series={[{ key: "reward", name: "Reward", color: "var(--series-1)" }, { key: "regret", name: "Regret", color: "var(--series-2)" }]}
                />
              </Section>
              <Section title="How often each option was chosen" className="max-w-xl">
                <Bars rows={(result.action_frequency ?? []).map((share: number, index: number) => ({ name: armName(index), share, text: percent(share) }))} />
              </Section>
            </>
          )}
        </div>
      </div>
    </Page>
  );
}
