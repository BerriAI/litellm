import { useState } from "react";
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

const isPresent = (values: Record<string, string | string[] | null>) =>
  Object.values(values).some((value) => value !== null && value.length > 0);

export const useLensView = (): readonly [LensView, (next: LensView) => void] => {
  const [{ section }, setParams] = useQueryStates(lensViewParsers);
  const [workspace] = useQueryStates(workspaceParsers);
  const [insights] = useQueryStates(insightsParsers);
  const [remembered, remember] = useStoredValue(rememberedView);
  const [opened, setOpened] = useState<LensView | null>(null);
  const fromInsightsLink = isPresent(insights) ? "insights" : null;
  const linked = section ?? (isPresent(workspace) ? "traces" : fromInsightsLink);
  if (linked && linked !== opened) setOpened(linked);
  const view = linked ?? opened ?? remembered;
  const select = (next: LensView) => {
    remember(next);
    setOpened(next);
    void setParams(
      next === "traces"
        ? { ...cleared(insightsParsers), section: next }
        : { ...cleared(workspaceParsers), section: null },
    );
  };
  return [view, select] as const;
};
