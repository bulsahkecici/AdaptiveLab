import { useState } from "react";
import Button from "../components/Button";
import { Lines } from "../components/charts";
import ErrorNote from "../components/ErrorNote";
import Figures from "../components/Figures";
import Page, { Section } from "../components/Page";
import { api } from "../services/api";
import { count, percent } from "../services/format";

export default function Uplift() {
  const [result, setResult] = useState<any>(null);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState("");
  async function run() {
    setError("");
    setRunning(true);
    try {
      setResult(await api("/evaluation/uplift", { method: "POST", body: JSON.stringify({ learner: "t_learner", n: 1500 }) }));
    } catch (err) {
      setError((err as Error).message);
    }
    setRunning(false);
  }
  const chart = (result?.qini?.fraction ?? []).map((fraction: number, index: number) => ({
    fraction,
    model: result.qini.qini[index],
    random: result.qini.random[index],
  }));
  return (
    <Page
      title="Uplift"
      lead="Finds the customers who buy because of an offer. The model is scored on generated customers it has not seen."
      actions={<Button disabled={running} onClick={run}>{running ? "Running…" : "Run uplift evaluation"}</Button>}
    >
      <ErrorNote message={error} />
      {!result && !error && <p className="text-muted">The run trains a model on half of 1,500 customers and ranks the other half.</p>}
      {result && (
        <>
          <Figures
            items={[
              { label: "Qini coefficient", value: result.qini_coefficient.toFixed(4), note: "random targeting scores 0" },
              { label: "Mean predicted uplift", value: result.mean_predicted_uplift.toFixed(3) },
              { label: "Scored on", value: count(result.n_held_out), note: "held-out customers" },
            ]}
          />
          <Section title="Extra outcomes as more customers get the offer" note="The further the solid line is above the dashed one, the better the model finds the right customers.">
            <Lines
              data={chart} x="fraction" xLabel="Customers targeted" height={320} formatX={(value) => percent(value)} formatY={(value) => String(Number(value.toFixed(3)))}
              series={[
                { key: "model", name: "Best customers first", color: "var(--series-1)" },
                { key: "random", name: "Random customers", color: "var(--muted)", dashed: true },
              ]}
            />
            <p className="mt-4 max-w-2xl text-sm text-muted">{result.note}</p>
          </Section>
        </>
      )}
    </Page>
  );
}
