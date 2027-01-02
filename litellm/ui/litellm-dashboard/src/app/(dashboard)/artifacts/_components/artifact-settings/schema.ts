import { z } from "zod";

const domainDraftSchema = z.object({ mode: z.enum(["off", "specific", "any"]), text: z.string() });

export const artifactSettingsSchema = z.object({
  links: domainDraftSchema,
  images: domainDraftSchema,
  data: domainDraftSchema,
});

export const artifactCapacityValue = z.number().int().positive();
export const artifactCapacitySchema = z.object({
  managed_by_config: z.boolean(),
  max_artifacts_per_user: artifactCapacityValue,
});

export type ArtifactSettingsValues = z.output<typeof artifactSettingsSchema>;
export type ArtifactCapacity = z.output<typeof artifactCapacitySchema>;
export type DomainKind = keyof ArtifactSettingsValues;
export type DomainDraft = z.output<typeof domainDraftSchema>;
