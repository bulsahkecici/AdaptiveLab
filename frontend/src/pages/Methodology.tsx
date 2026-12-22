import Page from "../components/Page";

const NOTES: [string, string][] = [
  ["Hidden true values", "The simulator knows the true expected reward of each option. Regret is computed afterwards, from those hidden values."],
  ["Missing outcomes", "A served offer with no outcome yet stays waiting until the outcome arrives. The policy does not learn from it before that."],
  ["Logged probability", "Every decision stores the probability that was actually used, after budget limits and forced exploration. Off-policy evaluation depends on it."],
  ["Thompson sampling", "It has no cheap exact probability, so the logged value is an estimate from 2,048 random draws."],
  ["Simulated customers", "The shop simulator's conversion rates are invented. Its amounts are no forecast for a real shop."],
];

export default function Methodology() {
  return (
    <Page title="Method notes" lead="How the numbers on the other pages are made.">
      <dl className="max-w-3xl border-t border-line">
        {NOTES.map(([title, text]) => (
          <div key={title} className="grid gap-x-8 gap-y-1 border-b border-line py-4 sm:grid-cols-[15rem_minmax(0,1fr)]">
            <dt className="font-semibold">{title}</dt>
            <dd>{text}</dd>
          </div>
        ))}
      </dl>
    </Page>
  );
}
