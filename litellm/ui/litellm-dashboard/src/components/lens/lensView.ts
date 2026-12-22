import { parseAsString, parseAsStringLiteral, useQueryStates } from "nuqs";

export const LENS_VIEWS = ["insights", "traces"] as const;
export type LensView = (typeof LENS_VIEWS)[number];

const lensViewParsers = { section: parseAsStringLiteral(LENS_VIEWS), tab: parseAsString };

/** Deep links into the Lens workspace carry its own `tab` param, so they still open Traces. */
export const resolveLensView = (section: LensView | null, workspaceTab: string | null): LensView =>
  section ?? (workspaceTab ? "traces" : "insights");

export const useLensView = (): readonly [LensView, (next: LensView) => void] => {
  const [{ section, tab }, setParams] = useQueryStates(lensViewParsers);
  const select = (next: LensView) =>
    void setParams({ section: next === resolveLensView(null, tab) ? null : next }, { history: "push" });
  return [resolveLensView(section, tab), select] as const;
};
