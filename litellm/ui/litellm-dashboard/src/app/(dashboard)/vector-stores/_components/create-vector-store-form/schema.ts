import { z } from "zod";

const fields = {
  name: z.string(),
  description: z.string(),
  provider: z.string(),
  providerParams: z.record(z.string(), z.unknown()),
};

export const createVectorStoreSchema = z.object(fields);

export type CreateVectorStoreFormValues = z.input<typeof createVectorStoreSchema>;

export const defaultCreateVectorStoreValues: CreateVectorStoreFormValues = {
  name: "",
  description: "",
  provider: "bedrock",
  providerParams: {},
};
