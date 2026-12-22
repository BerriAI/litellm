import { parseAsString, parseAsStringLiteral, useQueryStates } from "nuqs";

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

const lensViewParsers = {
  section: parseAsStringLiteral(LENS_VIEWS),
  ...Object.fromEntries(LENS_WORKSPACE_PARAMETERS.map((key) => [key, parseAsString])),
};

export const resolveLensView = (section: LensView | null, hasWorkspaceLocation: boolean): LensView =>
  section ?? (hasWorkspaceLocation ? "traces" : "insights");

export const useLensView = (): readonly [LensView, (next: LensView) => void] => {
  const [{ section, ...workspace }, setParams] = useQueryStates(lensViewParsers);
  const hasWorkspaceLocation = Object.values(workspace).some((value) => value !== null);
  const select = (next: LensView) =>
    void setParams(
      { section: next === resolveLensView(null, hasWorkspaceLocation) ? null : next },
      { history: "push" },
    );
  return [resolveLensView(section, hasWorkspaceLocation), select] as const;
};
