import { ComponentProps, useId } from "react";

const caption = "mb-1 block text-sm text-muted";

// The label sits beside the control, not around it, so a select's options do not become part of its name.
export function Input({ label, ...props }: ComponentProps<"input"> & { label: string }) {
  const id = useId();
  return (
    <div>
      <label htmlFor={id} className={caption}>{label}</label>
      <input id={id} className="control" {...props} />
    </div>
  );
}

export function Select({ label, ...props }: ComponentProps<"select"> & { label: string }) {
  const id = useId();
  return (
    <div>
      <label htmlFor={id} className={caption}>{label}</label>
      <select id={id} className="control" {...props} />
    </div>
  );
}
