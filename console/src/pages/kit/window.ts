import type { WindowSpec } from './types';
import type { Values } from './write';

const DAY_MS = 86_400_000;

const day = (at: Date): string => at.toISOString().slice(0, 10);

/** The default `from` and `to` of a window: the last `days`. A day window with an exclusive end
 * ends tomorrow, so that today is part of it. */
export function defaultWindow(spec: WindowSpec, now: Date = new Date()): Values {
  if (spec.timestamps === true) {
    return {
      from: new Date(now.getTime() - spec.days * DAY_MS).toISOString(),
      to: now.toISOString(),
    };
  }
  const end = spec.inclusive === true ? now : new Date(now.getTime() + DAY_MS);
  return { from: day(new Date(end.getTime() - spec.days * DAY_MS)), to: day(end) };
}

export type WindowFault = 'invalid' | 'order' | 'long';

const DAY_FORM = /^\d{4}-\d{2}-\d{2}$/;

function instant(spec: WindowSpec, raw: string | undefined): number {
  const text = (raw ?? '').trim();
  if (spec.timestamps !== true && !DAY_FORM.test(text)) return Number.NaN;
  return Date.parse(text);
}

/** Why a window would be refused by the gateway, or undefined when it would not: the same rules
 * as the server (a day or an instant, `to` after `from`, at most `maxDays`). */
export function windowFault(spec: WindowSpec, values: Values): WindowFault | undefined {
  const from = instant(spec, values['from']);
  const to = instant(spec, values['to']);
  if (Number.isNaN(from) || Number.isNaN(to)) return 'invalid';
  const inclusive = spec.inclusive === true && spec.timestamps !== true;
  if (inclusive ? to < from : to <= from) return 'order';
  const days = (to - from) / DAY_MS + (inclusive ? 1 : 0);
  return days > spec.maxDays ? 'long' : undefined;
}
