import { useEffect, useSyncExternalStore } from "react";
import { parseAsStringLiteral, useQueryStates } from "nuqs";
import { z } from "zod";
import { storageKey, useStoredValue } from "@/lib/storage";
import { insightsFilterParsers, insightsSelectionParsers, workspaceParsers } from "./lensUrlState";

const LENS_VIEWS = ["insights", "traces"] as const;
type LensView = (typeof LENS_VIEWS)[number];

const insightsParsers = { ...insightsFilterParsers, ...insightsSelectionParsers };
const sectionParsers = { section: parseAsStringLiteral(LENS_VIEWS) };
const lensViewParsers = { ...workspaceParsers, ...insightsParsers, ...sectionParsers };

const cleared = (parsers: Record<string, unknown>) =>
  Object.fromEntries(Object.keys(parsers).map((key) => [key, null]));

const rememberedView = storageKey<LensView>("local", "litellm-lens-view", z.enum(LENS_VIEWS), "insights");

const visit = { opened: null as LensView | null, listeners: new Set<() => void>() };

const setOpened = (next: LensView | null) => {
  visit.opened = next;
  visit.listeners.forEach((notify) => notify());
};

const subscribeToVisit = (notify: () => void) => {
  visit.listeners.add(notify);
  return () => void visit.listeners.delete(notify);
};

const isPresent = (values: Record<string, string | string[] | null>) =>
  Object.values(values).some((value) => value !== null && value.length > 0);

const linkedView = (
  section: LensView | null,
  workspace: Record<string, string | string[] | null>,
  insights: Record<string, string | string[] | null>,
): LensView | null => {
  if (section) return section;
  if (isPresent(workspace)) return "traces";
  return isPresent(insights) ? "insights" : null;
};

export const useKeepOpenedLensView = (): void => {
  const [{ section }] = useQueryStates(sectionParsers);
  const [workspace] = useQueryStates(workspaceParsers);
  const [insights] = useQueryStates(insightsParsers);
  const linked = linkedView(section, workspace, insights);
  useEffect(() => {
    if (linked) setOpened(linked);
  }, [linked]);
  useEffect(() => () => setOpened(null), []);
};

export const useLensView = (): readonly [LensView, (next: LensView) => void] => {
  const [{ section }, setParams] = useQueryStates(lensViewParsers);
  const [workspace] = useQueryStates(workspaceParsers);
  const [insights] = useQueryStates(insightsParsers);
  const [remembered, remember] = useStoredValue(rememberedView);
  const opened = useSyncExternalStore(
    subscribeToVisit,
    () => visit.opened,
    () => null,
  );
  const view = linkedView(section, workspace, insights) ?? opened ?? remembered;
  const select = (next: LensView) => {
    remember(next);
    setOpened(null);
    void setParams(
      next === "traces"
        ? { ...cleared(insightsParsers), section: next }
        : { ...cleared(workspaceParsers), section: null },
    );
  };
  return [view, select] as const;
};
