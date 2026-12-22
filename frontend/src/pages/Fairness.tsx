import { useEffect, useState } from "react";
import ErrorNote from "../components/ErrorNote";
import Page, { Section, TableWrap } from "../components/Page";
import { api } from "../services/api";
import { count, offerName, OFFERS, percent, sentence } from "../services/format";

export default function Fairness() {
  const [audit, setAudit] = useState<any>(null);
  const [error, setError] = useState("");
  useEffect(() => {
    api("/fairness/audit").then(setAudit).catch((err) => setError(err.message));
  }, []);
  const segments = Object.entries<any>(audit?.segments ?? {});
  const gaps = Object.entries<any>(audit?.exposure_gaps ?? {}).sort((a, b) => b[1].gap - a[1].gap);
  return (
    <Page title="Fairness" lead="Which customers get which offers. A gap alone does not prove unfair treatment.">
      <ErrorNote message={error} />
      {audit && segments.length === 0 && <p>No offer has been served yet.</p>}
      {segments.length > 0 && (
        <Section title="Offers by customer segment" className="mb-12">
          <ul className="mb-5 flex flex-wrap gap-x-5 gap-y-1 text-sm">
            {OFFERS.map(({ id, name, color }) => (
              <li key={id} className="inline-flex items-center gap-2"><span aria-hidden className="h-3 w-3" style={{ background: color }} />{name}</li>
            ))}
          </ul>
          <div className="grid gap-5">
            {segments.map(([name, row]) => (
              <div key={name}>
                <div className="mb-1 flex justify-between gap-4 text-sm">
                  <span className="font-medium">{sentence(name)}</span>
                  <span className="text-muted">{count(row.n)} {row.n === 1 ? "decision" : "decisions"}</span>
                </div>
                <div className="flex h-7 gap-0.5" role="img" aria-label={OFFERS.map((o) => `${o.name} ${percent(row.exposure[o.id] ?? 0)}`).join(", ")}>
                  {OFFERS.filter(({ id }) => row.exposure[id]).map(({ id, name: offer, color }) => (
                    <div key={id} title={`${offer}: ${percent(row.exposure[id], 1)}`} style={{ width: `${row.exposure[id] * 100}%`, background: color }} />
                  ))}
                </div>
              </div>
            ))}
          </div>
          <div className="mt-8">
            <TableWrap>
              <table>
                <thead>
                  <tr>
                    <th>Segment</th>
                    {OFFERS.map(({ id, name }) => <th key={id} className="num">{name}</th>)}
                    <th className="num">Mean reward</th><th className="num">Waiting</th>
                  </tr>
                </thead>
                <tbody>
                  {segments.map(([name, row]) => (
                    <tr key={name}>
                      <td className="font-medium">{sentence(name)}</td>
                      {OFFERS.map(({ id }) => <td key={id} className="num">{percent(row.exposure[id] ?? 0)}</td>)}
                      <td className="num">{row.mean_reward == null ? "–" : row.mean_reward.toFixed(2)}</td>
                      <td className="num">{count(row.pending_rewards)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </TableWrap>
          </div>
        </Section>
      )}
      {segments.length > 1 && (
        <Section title="Largest gaps" note="The segment that sees an offer most, compared with the one that sees it least.">
          <TableWrap>
            <table>
              <thead><tr><th>Offer</th><th>Sees it most</th><th>Sees it least</th><th className="num">Gap</th></tr></thead>
              <tbody>
                {gaps.map(([offer, row]) => (
                  <tr key={offer}>
                    <td className="font-medium">{offerName(offer)}</td>
                    <td>{sentence(row.most_exposed)}</td>
                    <td>{sentence(row.least_exposed)}</td>
                    <td className="num">{(row.gap * 100).toFixed(0)} points</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </TableWrap>
        </Section>
      )}
    </Page>
  );
}
