import { useEffect, useState } from "react";

type RequestRead<T> = { status: "loading" } | { status: "ready"; value: T } | { status: "error" };

export function useRequestRead<T>(load: (signal: AbortSignal) => Promise<T>) {
  const [attempt, setAttempt] = useState(0);
  const [result, setResult] = useState<{ load: typeof load; attempt: number; read: RequestRead<T> }>();

  useEffect(() => {
    const abort = new AbortController();
    async function read() {
      try {
        const value = await load(abort.signal);
        if (!abort.signal.aborted) setResult({ load, attempt, read: { status: "ready", value } });
      } catch {
        if (!abort.signal.aborted) setResult({ load, attempt, read: { status: "error" } });
      }
    }
    void read();
    return () => abort.abort();
  }, [attempt, load]);

  const read = result?.load === load && result.attempt === attempt ? result.read : { status: "loading" as const };
  return [read, () => setAttempt((current) => current + 1)] as const;
}
