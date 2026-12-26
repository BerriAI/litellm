import type { z } from "zod";

import type { Artifact } from "../../api";
import type { artifactShareSchema } from "./schema";

type ArtifactShareValues = z.output<typeof artifactShareSchema>;

export const toArtifactShareForm = (artifact: Artifact | null): ArtifactShareValues => ({
  visibility: artifact?.visibility ?? "private",
  recipients: artifact?.shared_with ?? [],
});

export const toRecipientIds = (recipients: ArtifactShareValues["recipients"]): string[] =>
  recipients.map((user) => user.user_id);
