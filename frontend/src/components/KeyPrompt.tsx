import { FormEvent, useEffect, useState } from "react";
import { KEY_NEEDED, setApiKey } from "../services/api";
import Button from "./Button";
import { Input } from "./Field";

/** Shown once the API refuses a request. The key stays in this browser tab only. */
export default function KeyPrompt() {
  const [needed, setNeeded] = useState(false);
  const [key, setKey] = useState("");
  useEffect(() => {
    const show = () => setNeeded(true);
    window.addEventListener(KEY_NEEDED, show);
    return () => window.removeEventListener(KEY_NEEDED, show);
  }, []);
  if (!needed) return null;
  function save(event: FormEvent) {
    event.preventDefault();
    setApiKey(key);
    window.location.reload();
  }
  return (
    <form className="mb-8 flex max-w-xl flex-wrap items-end gap-3 rounded border border-ink p-4" onSubmit={save}>
      <div className="min-w-60 flex-1">
        <Input label="This API needs a key. Enter the admin key." type="password" autoComplete="off" value={key} onChange={(e) => setKey(e.target.value)} />
      </div>
      <Button type="submit">Use key</Button>
    </form>
  );
}
