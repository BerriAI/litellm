import { buildBulkGenerateKeysRequest, type BulkGenerateKeysFormValues } from "../bulkGenerateTeamKeys";

export const mapBulkGenerateKeysRequest = (teamId: string, values: BulkGenerateKeysFormValues) =>
  buildBulkGenerateKeysRequest(teamId, values);
