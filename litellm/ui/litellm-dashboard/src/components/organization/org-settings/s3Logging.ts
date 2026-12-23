import type { TFunction } from "i18next";
import { z } from "zod";

import { ORGANIZATION_S3_CALLBACK } from "@/components/callback_info_helpers";

type OrgMetadata = Readonly<Record<string, unknown>>;

const loggingEntrySchema = z.looseObject({
  callback_name: z.string().min(1).catch("unknown"),
  callback_type: z.string().catch("success_and_failure"),
  callback_vars: z.record(z.string(), z.string().catch("")).catch({}),
});

type LoggingEntry = z.output<typeof loggingEntrySchema>;

const storedEntriesSchema = z.array(loggingEntrySchema.catch(() => loggingEntrySchema.parse({})));

const emptyLoggingSchema = z.union([z.undefined(), z.null(), z.literal(""), z.strictObject({})]);

const parseJsonOr = (raw: string, fallback: unknown): unknown => {
  try {
    return JSON.parse(raw);
  } catch {
    return fallback;
  }
};

export const storedLogging = (metadata: OrgMetadata | null | undefined): LoggingEntry[] => {
  const logging = metadata?.logging;
  if (emptyLoggingSchema.safeParse(logging).success) {
    return [];
  }
  const decoded = typeof logging === "string" ? parseJsonOr(logging, logging) : logging;
  return storedEntriesSchema.parse(Array.isArray(decoded) ? decoded : [decoded]);
};

export const withoutLogging = (metadata: OrgMetadata | null | undefined): Record<string, unknown> =>
  Object.fromEntries(Object.entries(metadata ?? {}).filter(([key]) => key !== "logging"));

const isS3Entry = (entry: LoggingEntry): boolean => entry.callback_name === ORGANIZATION_S3_CALLBACK;

const withoutBlankVars = (vars: Record<string, string>): Record<string, string> =>
  Object.fromEntries(
    Object.entries(vars)
      .map(([name, value]) => [name, value.trim()])
      .filter(([, value]) => value !== ""),
  );

const s3EventTypeSchema = z.enum(["success", "failure", "success_and_failure"]).catch("success_and_failure");

const entryToSave = (entry: LoggingEntry): LoggingEntry =>
  isS3Entry(entry)
    ? {
        ...entry,
        callback_type: s3EventTypeSchema.parse(entry.callback_type),
        callback_vars: withoutBlankVars(entry.callback_vars),
      }
    : entry;

export const metadataWithLogging = (
  metadata: OrgMetadata | null | undefined,
  entries: readonly LoggingEntry[],
): Record<string, unknown> => ({
  ...withoutLogging(metadata),
  ...(entries.length > 0 && { logging: entries.map(entryToSave) }),
});

export const buildS3LoggingSchema = (t: TFunction) =>
  z.object({
    s3_logging: z
      .array(loggingEntrySchema)
      .refine(
        (entries) =>
          entries.filter(isS3Entry).every((entry) => (entry.callback_vars.s3_bucket_name ?? "").trim() !== ""),
        t("organizations.settingsForm.errors.bucketRequired"),
      ),
  });
