import { z } from "zod";
import type { TeamKeyBulkInputs } from "../teamKeyBulkActions";

const fields = {
  budget: z.string(),
  tpm: z.string(),
  rpm: z.string(),
  duration: z.string(),
};

export const teamKeysBulkEditSchema = z.object(fields);

export const emptyTeamKeysBulkInputs: TeamKeyBulkInputs = {
  budget: "",
  tpm: "",
  rpm: "",
  duration: "",
};
