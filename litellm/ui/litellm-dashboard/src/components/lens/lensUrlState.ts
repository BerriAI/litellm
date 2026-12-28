import { createParser, parseAsArrayOf, parseAsString } from "nuqs";

const WORKSPACE_PARAMETERS = [
  "tab",
  "company_scope",
  "skill_date",
  "days",
  "start",
  "end",
  "group_by",
  "match",
  "from",
  "to",
  "trace",
  "trace_ref",
  "span",
  "agent",
  "signal",
  "view",
  "span_tab",
  "experience",
  "demo",
  "demo_view",
  "prompt",
  "prompt_version",
  "prompt_view",
  "prompt_tab",
] as const;

const isCalendarDay = (value: string): boolean => {
  const date = new Date(`${value}T00:00:00Z`);
  return !Number.isNaN(date.getTime()) && date.toISOString().slice(0, 10) === value;
};

const parseAsDay = createParser({
  parse: (value) => (isCalendarDay(value) ? value : null),
  serialize: String,
});
const parseAsIds = parseAsArrayOf(parseAsString).withDefault([]);

export const workspaceParsers = Object.fromEntries(WORKSPACE_PARAMETERS.map((key) => [key, parseAsString]));

export const insightsFilterParsers = {
  date_from: parseAsDay,
  date_to: parseAsDay,
  organization: parseAsIds,
  team: parseAsIds,
  project: parseAsIds,
  user: parseAsIds,
  client: parseAsIds,
  model: parseAsIds,
};

export const insightsSelectionParsers = {
  selected_team: parseAsString,
  selected_user: parseAsString,
  selected_task: parseAsString,
};
