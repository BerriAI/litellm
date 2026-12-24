import type { TFunction } from "i18next";

export const formatUtcDay = (t: TFunction, day: string): string =>
  t("format.date", { val: new Date(`${day}T00:00:00Z`), timeZone: "UTC" });
