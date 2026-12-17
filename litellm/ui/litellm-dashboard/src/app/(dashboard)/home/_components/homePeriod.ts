import { createParser, parseAsStringLiteral } from "nuqs";

export const PERIODS = ["7", "30", "90"] as const;

const utcDate = (date: Date) => date.toISOString().slice(0, 10);

export function parseHomeDay(value: string, today = utcDate(new Date())) {
  if (!/^\d{4}-\d{2}-\d{2}$/.test(value) || value < "0001-01-01" || value > today) return null;
  const date = new Date(`${value}T00:00:00Z`);
  return Number.isFinite(date.getTime()) && utcDate(date) === value ? value : null;
}

export const homePeriodParsers = {
  homeDays: parseAsStringLiteral(PERIODS).withDefault("7"),
  homeDate: createParser({ parse: parseHomeDay, serialize: (value) => value }),
};

export function homeDateRange(days: number, day: string | null, now: Date) {
  if (day) return { start: day, end: day };
  return { start: utcDate(new Date(now.getTime() - (days - 1) * 86_400_000)), end: utcDate(now) };
}
