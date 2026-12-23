import { z } from "zod";

const edit = z.string().optional();

const fields = {
  name: edit,
  description: edit,
  url: edit,
  streaming: edit,
  skills: edit,
  model: edit,
  cost: edit,
  options: edit,
  headers: edit,
  forward: edit,
};

/** Only what the member changed themselves. A field left alone stays undefined and follows the agent. */
export const proposalEditsSchema = z.object(fields);

export type ProposalEdits = z.infer<typeof proposalEditsSchema>;
