import type { TFunction } from "i18next";
import { z } from "zod";
import { mapTeamKeyBulkEdit } from "./mapper";
import type { TeamKeyBulkAction, TeamKeyBulkInputs } from "../teamKeyBulkActions";

const fields = {
  budget: z.string(),
  tpm: z.string(),
  rpm: z.string(),
  duration: z.string(),
};

export const teamKeysBulkEditSchema = z.object(fields);

const isNonNegativeSafeInteger = (raw: string): boolean => {
  const trimmed = raw.trim();
  if (trimmed === "") return true;
  const parsed = Number(trimmed);
  return Number.isSafeInteger(parsed) && parsed >= 0;
};

export const buildTeamKeysBulkEditSchema = (action: Exclude<TeamKeyBulkAction, "delete">, t: TFunction) =>
  teamKeysBulkEditSchema.superRefine((values, ctx) => {
    if (action === "budget") {
      if (mapTeamKeyBulkEdit("budget", values) === null) {
        ctx.addIssue({
          code: "custom",
          path: ["budget"],
          message: t("teams.virtualKeysTable.bulkActions.invalid.budget"),
        });
      }
      return;
    }

    if (action === "rateLimits") {
      const message = t("teams.virtualKeysTable.bulkActions.invalid.rateLimits");
      const tpmValid = isNonNegativeSafeInteger(values.tpm);
      const rpmValid = isNonNegativeSafeInteger(values.rpm);
      if (!tpmValid) {
        ctx.addIssue({ code: "custom", path: ["tpm"], message });
      }
      if (!rpmValid) {
        ctx.addIssue({ code: "custom", path: ["rpm"], message });
      }
      const bothEmpty = values.tpm.trim() === "" && values.rpm.trim() === "";
      if (tpmValid && rpmValid && bothEmpty) {
        ctx.addIssue({ code: "custom", path: ["tpm"], message });
      }
      return;
    }

    if (action === "expiry" && mapTeamKeyBulkEdit("expiry", values) === null) {
      ctx.addIssue({
        code: "custom",
        path: ["duration"],
        message: t("teams.virtualKeysTable.bulkActions.invalid.expiry"),
      });
    }
  });

export const emptyTeamKeysBulkInputs: TeamKeyBulkInputs = {
  budget: "",
  tpm: "",
  rpm: "",
  duration: "",
};
