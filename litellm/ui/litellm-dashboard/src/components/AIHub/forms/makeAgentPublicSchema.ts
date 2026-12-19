import { z } from "zod";

export const makeAgentPublicSchema = z.object({
  agentIds: z.array(z.string()),
});

export type MakeAgentPublicValues = z.output<typeof makeAgentPublicSchema>;
