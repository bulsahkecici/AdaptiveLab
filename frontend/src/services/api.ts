const API = "/api/v1";
const KEY = "adaptivelab-api-key";
export const KEY_NEEDED = "adaptivelab-key-needed";

export function setApiKey(key: string) {
  sessionStorage.setItem(KEY, key);
}

function keyHeader(): Record<string, string> {
  const key = sessionStorage.getItem(KEY);
  return key ? { "X-API-Key": key } : {};
}

/** FastAPI puts the reason in `detail`: a string, or a list of field errors. */
export function errorMessage(status: number, body: string): string {
  try {
    const { detail } = JSON.parse(body);
    if (typeof detail === "string") return detail;
    if (Array.isArray(detail)) {
      return detail.map((item) => `${(item.loc ?? []).slice(1).join(".")}: ${item.msg}`).join("; ");
    }
  } catch {
    // Not JSON, for example a proxy error page.
  }
  return `Request failed (${status}). Is the API running?`;
}

export async function api<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API}${path}`, {
    ...init,
    headers: { "Content-Type": "application/json", ...keyHeader(), ...(init?.headers || {}) },
  });
  if (response.status === 401 || response.status === 403) window.dispatchEvent(new Event(KEY_NEEDED));
  if (!response.ok) {
    throw new Error(errorMessage(response.status, await response.text()));
  }
  return response.json() as Promise<T>;
}

export const post = <T = any>(path: string, body: unknown = {}) => api<T>(path, { method: "POST", body: JSON.stringify(body) });

/** Ask again until `done` accepts the answer. For jobs the API runs in the background. */
export async function poll<T>(path: string, done: (value: T) => boolean): Promise<T> {
  for (;;) {
    const value = await api<T>(path);
    if (done(value)) return value;
    await new Promise((resolve) => setTimeout(resolve, 700));
  }
}
