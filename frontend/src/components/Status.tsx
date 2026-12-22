const TONES: Record<string, string> = {
  running: "good", validated: "good", active: "good", completed: "good", passed: "good", stable: "good",
  paused: "warn", validating: "warn", shadow: "warn", canary: "warn", ramp: "warn", queued: "warn", inconclusive: "warn",
  rejected: "bad", failed: "bad", rolled_back: "bad", drift_drop: "bad",
};
const COLORS: Record<string, string> = { good: "text-good", warn: "text-warn", bad: "text-bad", none: "text-muted" };

/** A state in words. The dot repeats it in colour. */
export default function Status({ state, label }: { state: string; label?: string }) {
  const key = state.toLowerCase();
  const text = label ?? key.replace(/_/g, " ");
  return (
    <span className={`inline-flex items-center gap-1.5 whitespace-nowrap text-sm font-medium ${COLORS[TONES[key] ?? "none"]}`}>
      <span aria-hidden className="h-2 w-2 rounded-full bg-current" />
      {text.charAt(0).toUpperCase() + text.slice(1)}
    </span>
  );
}
