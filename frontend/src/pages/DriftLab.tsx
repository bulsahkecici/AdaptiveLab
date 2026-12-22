import { RacePage } from "./Comparison";

export default function DriftLab() {
  return (
    <RacePage
      title="Drift lab"
      lead="Four policies play the same 1,000 rounds. Halfway through, the best option becomes the worst."
      hint="Forgetting old data does not always pay off in a run this short. This is a single seed, so use the benchmark for conclusions."
      algorithms={["ucb1", "sliding_window_ucb", "discounted_ucb", "discounted_thompson"]}
      settings={{ horizon: 1000, seed: 4, drift: "abrupt" }}
    />
  );
}
