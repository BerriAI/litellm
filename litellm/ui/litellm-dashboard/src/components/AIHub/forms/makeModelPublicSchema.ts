import { z } from "zod";

export const makeModelPublicSchema = z.object({
  modelGroups: z.array(z.string()),
});

export type MakeModelPublicValues = z.output<typeof makeModelPublicSchema>;
