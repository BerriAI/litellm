import { OTHER_COLOR } from "@/app/(dashboard)/usage/_components/components/overview/overviewData";
import type { ActivityDay } from "./insightsTypes";

export type ActivityMetric = "sessions" | "spend";
export type ActivityDimension = "byTask" | "byModel";

export interface ActivitySeries {
  key: string;
  total: number;
  color: string;
}

export interface ActivityBreakdown {
  series: ActivitySeries[];
  days: Record<string, string | number>[];
  total: number;
}

export const OTHER_SERIES = "other_series";
const TASK_COLORS = [1, 2, 3, 4, 5, 6].map((slot) => `var(--insight-task-${slot})`);
const MODEL_COLORS = [1, 2, 3, 4, 5].map((slot) => `var(--insight-model-${slot})`);
const PINNED_TASKS = ["code_review", "testing", "debugging", "feature"];

const pinnedColor = (task: string): string | undefined => TASK_COLORS[PINNED_TASKS.indexOf(task)];

const taskColors = (tasks: readonly string[]): ReadonlyMap<string, string> => {
  const taken = new Set(tasks.map(pinnedColor));
  const byPreference = [...TASK_COLORS.slice(PINNED_TASKS.length), ...TASK_COLORS.slice(0, PINNED_TASKS.length)];
  const spare = byPreference.filter((color) => !taken.has(color));
  const unpinned = tasks.filter((task) => !PINNED_TASKS.includes(task)).toSorted();
  return new Map(tasks.map((task) => [task, pinnedColor(task) ?? spare[unpinned.indexOf(task)]]));
};

const modelColors = (models: readonly string[]): ReadonlyMap<string, string> => {
  const gptFirst = models.toSorted(
    (a, b) => Number(b.startsWith("gpt")) - Number(a.startsWith("gpt")) || a.localeCompare(b),
  );
  return new Map(gptFirst.map((model, i) => [model, MODEL_COLORS[i]]));
};

export const activityBreakdown = (
  days: readonly ActivityDay[],
  dimension: ActivityDimension,
  metric: ActivityMetric,
): ActivityBreakdown => {
  const names = [...new Set(days.flatMap((day) => Object.keys(day[dimension])))];
  const totalOf = (name: string, key: ActivityMetric) =>
    days.reduce((sum, day) => sum + (day[dimension][name]?.[key] ?? 0), 0);
  const ranked = names.toSorted((a, b) => totalOf(b, "sessions") - totalOf(a, "sessions"));
  const slots = dimension === "byTask" ? TASK_COLORS.length : MODEL_COLORS.length;
  const shown = ranked.slice(0, slots);
  const folded = ranked.slice(slots);
  const colors = dimension === "byTask" ? taskColors(shown) : modelColors(shown);
  const valueOn = (day: ActivityDay, name: string) => day[dimension][name]?.[metric] ?? 0;
  const foldedOn = (day: ActivityDay) => folded.reduce((sum, name) => sum + valueOn(day, name), 0);
  const series = shown.map((key) => ({ key, total: totalOf(key, metric), color: colors.get(key) ?? OTHER_COLOR }));
  const other = { key: OTHER_SERIES, total: days.reduce((sum, day) => sum + foldedOn(day), 0), color: OTHER_COLOR };
  return {
    series: folded.length > 0 ? [...series, other] : series,
    days: days.map((day) => ({
      date: day.date,
      ...Object.fromEntries(shown.map((name) => [name, valueOn(day, name)])),
      ...(folded.length > 0 && { [OTHER_SERIES]: foldedOn(day) }),
    })),
    total: names.reduce((sum, name) => sum + totalOf(name, metric), 0),
  };
};
