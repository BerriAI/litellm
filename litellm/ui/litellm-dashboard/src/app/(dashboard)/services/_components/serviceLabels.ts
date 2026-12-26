import type { TFunction } from "i18next";

import type { ServiceDefinition } from "@/app/(dashboard)/hooks/services/useServices";

import { EACH_PERSON, SHARED_DEFAULT } from "./serviceForm";

export const typeLabel = (type: ServiceDefinition["type"], t: TFunction): string =>
  type === "http" ? t("services.types.http") : t("services.types.postgres");

export const sourceLabel = (source: string, t: TFunction): string => {
  if (source === SHARED_DEFAULT) return t("services.sources.default");
  if (source === EACH_PERSON) return t("services.sources.user");
  return source;
};
