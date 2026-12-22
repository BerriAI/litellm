import { parseAsString, parseAsStringLiteral, useQueryStates } from "nuqs";
import { z } from "zod";
import { storageKey, useStoredValue } from "@/lib/storage";

export const LENS_VIEWS = ["insights", "traces"] as const;
export type LensView = (typeof LENS_VIEWS)[number];

export const LENS_WORKSPACE_PARAMETERS = [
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

const LENS_INSIGHTS_PARAMETERS = [
  "date_from",
  "date_to",
  "organization",
  "team",
  "project",
  "user",
  "client",
  "model",
  "selected_team",
  "selected_user",
  "selected_task",
] as const;

const textParsers = (keys: readonly string[]) => Object.fromEntries(keys.map((key) => [key, parseAsString]));
const cleared = (keys: readonly string[]) => Object.fromEntries(keys.map((key) => [key, null]));

const workspaceParsers = textParsers(LENS_WORKSPACE_PARAMETERS);
const insightsParsers = textParsers(LENS_INSIGHTS_PARAMETERS);
const sectionParsers = { section: parseAsStringLiteral(LENS_VIEWS) };
const lensViewParsers = { ...workspaceParsers, ...insightsParsers, ...sectionParsers };

const rememberedView = storageKey<LensView>("local", "litellm-lens-view", z.enum(LENS_VIEWS), "insights");

const isPresent = (values: Record<string, string | null>) => Object.values(values).some((value) => value !== null);

export const useLensView = (): readonly [LensView, (next: LensView) => void] => {
  const [{ section }, setParams] = useQueryStates(lensViewParsers);
  const [workspace] = useQueryStates(workspaceParsers);
  const [insights] = useQueryStates(insightsParsers);
  const [remembered, remember] = useStoredValue(rememberedView);
  const fromInsightsLink = isPresent(insights) ? "insights" : remembered;
  const view = section ?? (isPresent(workspace) ? "traces" : fromInsightsLink);
  const select = (next: LensView) => {
    remember(next);
    void setParams(
      next === "traces"
        ? { ...cleared(LENS_INSIGHTS_PARAMETERS), section: next }
        : { ...cleared(LENS_WORKSPACE_PARAMETERS), section: null },
    );
  };
  return [view, select] as const;
};
