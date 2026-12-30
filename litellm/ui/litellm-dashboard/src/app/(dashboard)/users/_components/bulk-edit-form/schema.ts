import { z } from "zod";

const bulkUserTeamFields = {
  selectedTeams: z.array(z.string()),
  teamBudget: z.number().nullable(),
  addToTeams: z.boolean(),
  updateAllUsers: z.boolean(),
};

export const bulkUserTeamSchema = z.object(bulkUserTeamFields);

export const bulkUserTeamDefaults = {
  selectedTeams: [],
  teamBudget: null,
  addToTeams: false,
  updateAllUsers: false,
};
