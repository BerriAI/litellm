import { useCallback, useEffect, useState } from 'react';

export type Load<T> =
  | { status: 'loading' }
  | { status: 'error'; error: unknown }
  | { status: 'ready'; data: T };

/** Runs `load` on mount and whenever `key` changes; `reload` runs it again. The three states a
 * page shows (loading, error, ready) are the three values of the result. With `pollMs` the read
 * repeats at that interval and replaces the data in place, without showing the loading state;
 * a failed read shows its failure. */
export function useLoad<T>(
  load: (signal: AbortSignal) => Promise<T>,
  key: string,
  pollMs?: number,
): { state: Load<T>; reload: () => void } {
  const [state, setState] = useState<Load<T>>({ status: 'loading' });
  const [round, setRound] = useState(0);
  // `key` stands for everything `load` closes over.
  const run = useCallback(load, [key]);

  useEffect(() => {
    const controller = new AbortController();
    setState({ status: 'loading' });
    const read = () =>
      run(controller.signal).then(
        (data) => {
          if (!controller.signal.aborted) setState({ status: 'ready', data });
        },
        (error: unknown) => {
          if (!controller.signal.aborted) setState({ status: 'error', error });
        },
      );
    void read();
    const timer = pollMs === undefined ? undefined : setInterval(() => void read(), pollMs);
    return () => {
      controller.abort();
      if (timer !== undefined) clearInterval(timer);
    };
  }, [run, round, pollMs]);

  const reload = useCallback(() => setRound((n) => n + 1), []);
  return { state, reload };
}
