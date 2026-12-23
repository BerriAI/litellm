import { z } from "zod";

const domainDraftSchema = z.object({ mode: z.enum(["off", "specific", "any"]), text: z.string() });

export const artifactSettingsSchema = z.object({
  links: domainDraftSchema,
  images: domainDraftSchema,
  data: domainDraftSchema,
});

export type ArtifactSettingsValues = z.output<typeof artifactSettingsSchema>;
export type DomainKind = keyof ArtifactSettingsValues;
export type DomainDraft = z.output<typeof domainDraftSchema>;
