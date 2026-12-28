import { z } from "zod";

import { ARTIFACT_VISIBILITIES } from "../../utils";

export const artifactShareSchema = z.object({
  visibility: z.enum(ARTIFACT_VISIBILITIES),
  recipients: z.array(z.object({ user_id: z.string(), user_email: z.string().nullable() })),
});
