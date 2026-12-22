import { ReactNode } from "react";

export type Figure = { label: string; value: ReactNode; note?: ReactNode };

/** Key numbers in one ruled row. */
export default function Figures({ items }: { items: Figure[] }) {
  return (
    <div className="mb-10 overflow-hidden border-y border-line py-4">
      {/* Shifted left, so the rule before the first figure of every line is cut off. */}
      <dl className="-ml-[21px] flex flex-wrap gap-y-5">
      {items.map(({ label, value, note }) => (
        <div key={label} className="min-w-[9.5rem] flex-1 border-l border-line px-5">
          <dt className="text-sm text-muted">{label}</dt>
          <dd className="mt-0.5 text-2xl font-semibold tabular-nums tracking-tight">{value}</dd>
          {note && <dd className="text-[13px] text-muted">{note}</dd>}
        </div>
      ))}
      </dl>
    </div>
  );
}
