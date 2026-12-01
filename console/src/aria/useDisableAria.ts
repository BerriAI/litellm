import { useCallback, useState } from 'react';

const PREFIX = 'litellm.console.aria.disabled.';

function read(user: string): boolean {
  try {
    return window.localStorage.getItem(PREFIX + user) === '1';
  } catch {
    return false;
  }
}

/** The per-user, per-browser switch that turns the assistant off. Only a convenience: it is kept
 * in this browser and is not shared with anyone. */
export function useDisableAria(user: string): [boolean, (disabled: boolean) => void] {
  const [disabled, setState] = useState(() => read(user));
  const set = useCallback(
    (value: boolean) => {
      try {
        if (value) window.localStorage.setItem(PREFIX + user, '1');
        else window.localStorage.removeItem(PREFIX + user);
      } catch {
        // Storage can be unavailable (private window); the switch then lasts for this page only.
      }
      setState(value);
    },
    [user],
  );
  return [disabled, set];
}
