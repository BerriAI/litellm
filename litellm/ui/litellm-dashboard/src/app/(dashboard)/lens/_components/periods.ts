import type { Period } from "./insightsTypes";

const DAY_MS = 86_400_000;
const CHART_MONTHS = 6;

const toDate = (day: string): Date => new Date(`${day}T00:00:00Z`);
const toDay = (date: Date): string => date.toISOString().slice(0, 10);

export const addDays = (day: string, count: number): string => toDay(new Date(toDate(day).getTime() + count * DAY_MS));

export const dayCount = ({ start, end }: Period): number =>
  Math.round((toDate(end).getTime() - toDate(start).getTime()) / DAY_MS) + 1;

export const daysIn = (period: Period): string[] =>
  Array.from({ length: Math.max(0, dayCount(period)) }, (_, i) => addDays(period.start, i));

export const isWithin = (day: string, { start, end }: Period): boolean => day >= start && day <= end;

export const overlap = (a: Period, b: Period): Period | null => {
  const start = a.start > b.start ? a.start : b.start;
  const end = a.end < b.end ? a.end : b.end;
  return start <= end ? { start, end } : null;
};

const monthOf = (day: string): string => day.slice(0, 7);

const shiftMonth = (month: string, offset: number): string => {
  const [year, index] = month.split("-").map(Number);
  return toDay(new Date(Date.UTC(year, index - 1 + offset, 1))).slice(0, 7);
};

const lastDay = (month: string): string => addDays(`${shiftMonth(month, 1)}-01`, -1);

export const isSingleMonth = ({ start, end }: Period): boolean => monthOf(start) === monthOf(end);

const sameDaysIn = (month: string, { start, end }: Period): Period => {
  const last = lastDay(month);
  const clip = (day: string) => {
    const moved = `${month}-${day.slice(8)}`;
    return moved > last ? last : moved;
  };
  return { start: clip(start), end: clip(end) };
};

export const previousPeriod = (period: Period): Period => {
  const sameDays = sameDaysIn(shiftMonth(monthOf(period.start), -1), period);
  if (isSingleMonth(period) && dayCount(sameDays) === dayCount(period)) return sameDays;
  const length = dayCount(period);
  return { start: addDays(period.start, -length), end: addDays(period.start, -1) };
};

export const chartPeriods = (period: Period): { month: string; period: Period }[] => {
  const lastMonth = monthOf(period.end);
  if (isSingleMonth(period)) {
    return Array.from({ length: CHART_MONTHS }, (_, i) => shiftMonth(lastMonth, i - CHART_MONTHS + 1)).map((month) => ({
      month,
      period: sameDaysIn(month, period),
    }));
  }
  const months = [...new Set(daysIn(period).map(monthOf))];
  return months.map((month) => ({
    month,
    period: overlap(period, { start: `${month}-01`, end: lastDay(month) }) ?? period,
  }));
};

export const monthToDate = (today: string): Period => ({ start: `${monthOf(today)}-01`, end: today });

export const trailingMonths = (today: string, months: number): Period => ({
  start: `${shiftMonth(monthOf(today), 1 - months)}-01`,
  end: today,
});

const DAY = { month: "short", day: "numeric", timeZone: "UTC" } as const;

export const dayLabel = (day: string, language: string): string => toDate(day).toLocaleDateString(language, DAY);

export const periodLabel = ({ start, end }: Period, language: string, withYear = true): string =>
  new Intl.DateTimeFormat(language, { ...DAY, year: withYear ? "numeric" : undefined })
    .formatRange(toDate(start), toDate(end))
    .replaceAll(" ", "");

export const monthLabels = (months: readonly string[], language: string): string[] => {
  const year = months.length > 12 ? "2-digit" : undefined;
  return months.map((month) =>
    toDate(`${month}-01`).toLocaleDateString(language, { month: "short", year, timeZone: "UTC" }),
  );
};
