import { CartesianGrid, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";

export type Series = { key: string; name: string; color: string; dashed?: boolean };
type Props = {
  data: Record<string, any>[];
  x: string;
  series: Series[];
  height?: number;
  xLabel?: string;
  formatX?: (value: number) => string;
  formatY?: (value: number) => string;
  marks?: { x: number; label: string }[];
};

const tick = { fill: "var(--muted)", fontSize: 12 };

function roundStep(span: number, count: number) {
  const power = 10 ** Math.floor(Math.log10(span / count));
  return power * ([1, 2, 5].find((m) => m * power >= span / count) ?? 10);
}
const multiples = (first: number, last: number, step: number) =>
  Array.from({ length: last - first + 1 }, (_, i) => Number(((first + i) * step).toPrecision(12)));

/** Round numbers inside the range, for the x axis. */
function xTicks(values: number[]) {
  const low = Math.min(...values), high = Math.max(...values);
  if (!(high > low)) return undefined;
  const step = roundStep(high - low, 5);
  return multiples(Math.ceil(low / step - 1e-9), Math.floor(high / step + 1e-9), step);
}

/** Round numbers around the range and zero, for the y axis. */
function yTicks(values: number[]) {
  const low = Math.min(0, ...values), high = Math.max(0, ...values);
  if (!(high > low)) return [0, 1];
  const step = roundStep(high - low, 5);
  return multiples(Math.floor(low / step + 1e-9), Math.ceil(high / step - 1e-9), step);
}

export function Lines({ data, x, series, height = 280, xLabel, formatX = String, formatY = String, marks = [] }: Props) {
  const levels = yTicks(data.flatMap((row) => series.map(({ key }) => Number(row[key]))));
  return (
    <figure className="m-0">
      {series.length > 1 && (
        <figcaption className="mb-2 flex flex-wrap gap-x-5 gap-y-1 text-sm">
          {series.map(({ key, name, color, dashed }) => (
            <span key={key} className="inline-flex items-center gap-2">
              <span aria-hidden className="w-5 border-t-2" style={{ borderColor: color, borderStyle: dashed ? "dashed" : "solid" }} />
              {name}
            </span>
          ))}
        </figcaption>
      )}
      <div style={{ height }}>
        <ResponsiveContainer>
          <LineChart data={data} margin={{ top: marks.length ? 20 : 8, right: 12, bottom: xLabel ? 16 : 0, left: 0 }}>
            <CartesianGrid vertical={false} stroke="var(--line)" />
            <XAxis
              dataKey={x} type="number" domain={["dataMin", "dataMax"]} ticks={xTicks(data.map((row) => Number(row[x])))} tick={tick} tickLine={false} axisLine={{ stroke: "var(--muted)" }}
              tickFormatter={formatX} label={xLabel ? { value: xLabel, position: "insideBottom", offset: -10, fill: "var(--muted)", fontSize: 12 } : undefined}
            />
            <YAxis width={48} domain={[levels[0], levels[levels.length - 1]]} ticks={levels} tick={tick} tickLine={false} axisLine={false} tickFormatter={formatY} />
            <Tooltip
              formatter={(value: number) => formatY(value)}
              labelFormatter={(value) => `${xLabel ?? ""} ${formatX(Number(value))}`.trim()}
              contentStyle={{ background: "var(--page)", border: "1px solid var(--line)", borderRadius: 4, fontSize: 13 }}
              itemStyle={{ color: "var(--ink)" }}
              labelStyle={{ color: "var(--muted)" }}
            />
            {marks.map((mark) => (
              <ReferenceLine key={mark.x} x={mark.x} stroke="var(--bad)" strokeDasharray="5 4" label={{ value: mark.label, position: "top", fill: "var(--bad)", fontSize: 12 }} />
            ))}
            {series.map(({ key, name, color, dashed }) => (
              <Line key={key} name={name} dataKey={key} stroke={color} strokeWidth={2} strokeDasharray={dashed ? "6 4" : undefined} dot={false} isAnimationActive={false} />
            ))}
          </LineChart>
        </ResponsiveContainer>
      </div>
    </figure>
  );
}

export type Bar = { name: string; share: number; text: string; color?: string };

/** Labelled horizontal bars. `share` is the filled part of the track, from 0 to 1. */
export function Bars({ rows }: { rows: Bar[] }) {
  return (
    <ul className="grid gap-3">
      {rows.map(({ name, share, text, color = "var(--series-1)" }) => (
        <li key={name}>
          <div className="flex justify-between gap-4 text-sm">
            <span>{name}</span>
            <span className="font-medium tabular-nums">{text}</span>
          </div>
          <div className="mt-1 h-2 bg-soft">
            <div className="h-full rounded-r-sm" style={{ width: `${Math.max(0, Math.min(1, share)) * 100}%`, background: color }} />
          </div>
        </li>
      ))}
    </ul>
  );
}
