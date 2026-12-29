import { z } from "zod";

const fields = {
  name: z.string(),
  credential: z.string().nullable(),
};

export const addDiscoveredAgentSchema = z.object(fields);

export type AddDiscoveredAgentFormValues = z.input<typeof addDiscoveredAgentSchema>;

export const defaultAddDiscoveredAgentValues = (name: string): AddDiscoveredAgentFormValues => ({
  name,
  credential: null,
});
