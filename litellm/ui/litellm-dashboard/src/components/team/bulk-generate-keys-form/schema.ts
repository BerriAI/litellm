import type { TFunction } from "i18next";
import { z } from "zod";
import {
  EMPTY_BULK_GENERATE_KEYS_FORM,
  USER_ID_PLACEHOLDER,
  type BulkGenerateKeysFormValues,
} from "../bulkGenerateTeamKeys";

const isBlank = (value: string): boolean => value.trim() === "";
const isNonNegativeNumber = (value: string): boolean => Number.isFinite(Number(value)) && Number(value) >= 0;
const isNonNegativeInteger = (value: string): boolean => isNonNegativeNumber(value) && Number.isInteger(Number(value));

const fields = {
  keyAliasTemplate: z
    .string()
    .refine((value) => isBlank(value) || value.includes(USER_ID_PLACEHOLDER), { message: "aliasNeedsUserId" }),
  duration: z.string(),
  maxBudget: z.string().refine((value) => isBlank(value) || isNonNegativeNumber(value), { message: "invalidBudget" }),
  tpmLimit: z.string().refine((value) => isBlank(value) || isNonNegativeInteger(value), { message: "invalidTpm" }),
  rpmLimit: z.string().refine((value) => isBlank(value) || isNonNegativeInteger(value), { message: "invalidRpm" }),
  sendInviteEmail: z.boolean(),
};

export const bulkGenerateKeysSchema = z.object(fields);

export const buildBulkGenerateKeysSchema = (t: TFunction) => {
  const translatedFields = {
    keyAliasTemplate: z.string().refine((value) => isBlank(value) || value.includes(USER_ID_PLACEHOLDER), {
      message: t("teams.bulkGenerateKeys.fields.alias.needsUserId"),
    }),
    duration: z.string(),
    maxBudget: z.string().refine((value) => isBlank(value) || isNonNegativeNumber(value), {
      message: t("teams.bulkGenerateKeys.fields.maxBudget.invalid"),
    }),
    tpmLimit: z.string().refine((value) => isBlank(value) || isNonNegativeInteger(value), {
      message: t("teams.bulkGenerateKeys.fields.wholeNumber"),
    }),
    rpmLimit: z.string().refine((value) => isBlank(value) || isNonNegativeInteger(value), {
      message: t("teams.bulkGenerateKeys.fields.wholeNumber"),
    }),
    sendInviteEmail: z.boolean(),
  };
  return z.object(translatedFields);
};

export const emptyBulkGenerateKeysForm: BulkGenerateKeysFormValues = EMPTY_BULK_GENERATE_KEYS_FORM;
