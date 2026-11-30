export const RUN_RATE_DAYS = 90;
const DAYS_PER_YEAR = 365;
const MILLISECONDS_PER_DAY = 86_400_000;

type GatewayRequestDay = {
  date: string;
  successful_requests: number;
  failed_requests: number;
};

const dateKey = (time: number) => new Date(time).toISOString().slice(0, 10);

export const runRateWindow = (now: Date) => {
  const today = Date.parse(dateKey(now.getTime()));
  return {
    start: dateKey(today - RUN_RATE_DAYS * MILLISECONDS_PER_DAY),
    end: dateKey(today - MILLISECONDS_PER_DAY),
  };
};

export const projectRunRate = (
  rows: readonly GatewayRequestDay[],
  { start, end }: ReturnType<typeof runRateWindow>,
  hasPriorActivity: boolean | null | undefined,
) => {
  const windowRows = rows.filter(({ date }) => date >= start && date <= end);
  if (windowRows.length === 0 && hasPriorActivity !== true) return null;

  const firstDay =
    hasPriorActivity === false
      ? windowRows.reduce((earliest, { date }) => (date < earliest ? date : earliest), end)
      : start;
  const days = (Date.parse(end) - Date.parse(firstDay)) / MILLISECONDS_PER_DAY + 1;
  const total = windowRows.reduce((requests, row) => requests + row.successful_requests + row.failed_requests, 0);
  const dailyAverage = total / days;
  return { days, total, dailyAverage, annualRequests: Math.round(dailyAverage * DAYS_PER_YEAR) };
};
