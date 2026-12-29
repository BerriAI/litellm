import {
  buildTeamKeyUpdateFields,
  type TeamKeyBulkEditAction,
  type TeamKeyBulkInputs,
  type TeamKeyUpdateFields,
} from "../teamKeyBulkActions";

export const mapTeamKeyBulkEdit = (
  action: TeamKeyBulkEditAction,
  inputs: TeamKeyBulkInputs,
): TeamKeyUpdateFields | null => buildTeamKeyUpdateFields(action, inputs);
