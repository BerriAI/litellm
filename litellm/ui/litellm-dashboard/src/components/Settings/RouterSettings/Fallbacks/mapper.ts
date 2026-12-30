import type { z } from "zod";
import type { FallbackGroup } from "./FallbackGroupConfig";
import type { addFallbacksSchema, editFallbacksSchema } from "./schema";

export type FallbackTarget = string | ({ model: string } & Record<string, unknown>);
export type FallbackEntry = Record<string, FallbackTarget[]>;
export type Fallbacks = FallbackEntry[];

export const fallbackTargetModel = (target: FallbackTarget): string =>
  typeof target === "string" ? target : target.model;

export const fallbackTargetOverrides = (target: FallbackTarget): string[] =>
  typeof target === "string" ? [] : Object.keys(target).filter((key) => key !== "model");

export const restoreFallbackOverrides = (models: string[], previous: FallbackTarget[] = []): FallbackTarget[] => {
  const unclaimed = [...previous];
  return models.map((model) => {
    const index = unclaimed.findIndex((target) => fallbackTargetModel(target) === model);
    return index === -1 ? model : unclaimed.splice(index, 1)[0];
  });
};

export const toFallbackGroups = (fallbacks: Fallbacks): FallbackGroup[] =>
  fallbacks.map((entry, index) => {
    const [primaryModel, targets] = Object.entries(entry)[0];
    return {
      id: (index + 1).toString(),
      primaryModel: primaryModel || null,
      fallbackModels: (targets || []).map(fallbackTargetModel),
    };
  });

export const fallbackTargetsByGroupId = (fallbacks: Fallbacks): Record<string, FallbackTarget[]> =>
  Object.fromEntries(fallbacks.map((entry, index) => [(index + 1).toString(), Object.values(entry)[0] || []]));

export const fromFallbackGroups = (groups: FallbackGroup[], saved: Record<string, FallbackTarget[]>): Fallbacks =>
  groups
    .filter((group) => group.primaryModel && group.fallbackModels.length > 0)
    .map((group) => ({ [group.primaryModel!]: restoreFallbackOverrides(group.fallbackModels, saved[group.id]) }));

export const newFallbackGroups = (): FallbackGroup[] => [{ id: "1", primaryModel: null, fallbackModels: [] }];

export function toEditFallbackGroup(entry: FallbackEntry): FallbackGroup {
  const primaryModel = Object.keys(entry)[0] ?? null;
  return {
    id: "edit",
    primaryModel,
    fallbackModels: primaryModel ? (entry[primaryModel] ?? []).map(fallbackTargetModel) : [],
  };
}

export function appendFallbacks(value: Fallbacks, { groups }: z.output<typeof addFallbacksSchema>): Fallbacks {
  return [...(value || []), ...groups.map((group) => ({ [group.primaryModel]: group.fallbackModels }))];
}

export function replaceFallbacks(value: Fallbacks, { group }: z.output<typeof editFallbacksSchema>): Fallbacks {
  const { primaryModel, fallbackModels } = group;
  return (value || []).map((entry) =>
    primaryModel in entry
      ? { ...entry, [primaryModel]: restoreFallbackOverrides(fallbackModels, entry[primaryModel]) }
      : entry,
  );
}
