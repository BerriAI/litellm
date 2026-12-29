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

export const emptyBulkGenerateKeysForm: BulkGenerateKeysFormValues = EMPTY_BULK_GENERATE_KEYS_FORM;
