import Papa from "papaparse";
import { DEFAULT_PROXY_ADMIN_USER_ID } from "@/utils/sentinels";
import type {
  BulkGenerateTeamKeysRequest,
  BulkGenerateTeamKeysResponse,
} from "@/app/(dashboard)/hooks/teams/useBulkGenerateTeamKeys";

export const USER_ID_PLACEHOLDER = "{user_id}";

export interface BulkGenerateKeysFormValues {
  keyAliasTemplate: string;
  duration: string;
  maxBudget: string;
  tpmLimit: string;
  rpmLimit: string;
  sendInviteEmail: boolean;
}

export const EMPTY_BULK_GENERATE_KEYS_FORM: BulkGenerateKeysFormValues = {
  keyAliasTemplate: "",
  duration: "",
  maxBudget: "",
  tpmLimit: "",
  rpmLimit: "",
  sendInviteEmail: false,
};

export type BulkGenerateKeysFormError = "aliasNeedsUserId" | "invalidBudget" | "invalidTpm" | "invalidRpm";

const isBlank = (value: string): boolean => value.trim() === "";
const isNonNegativeNumber = (value: string): boolean => Number.isFinite(Number(value)) && Number(value) >= 0;
const isNonNegativeInteger = (value: string): boolean => isNonNegativeNumber(value) && Number.isInteger(Number(value));

export const validateBulkGenerateKeysForm = (values: BulkGenerateKeysFormValues): BulkGenerateKeysFormError[] => [
  ...(!isBlank(values.keyAliasTemplate) && !values.keyAliasTemplate.includes(USER_ID_PLACEHOLDER)
    ? (["aliasNeedsUserId"] as const)
    : []),
  ...(!isBlank(values.maxBudget) && !isNonNegativeNumber(values.maxBudget) ? (["invalidBudget"] as const) : []),
  ...(!isBlank(values.tpmLimit) && !isNonNegativeInteger(values.tpmLimit) ? (["invalidTpm"] as const) : []),
  ...(!isBlank(values.rpmLimit) && !isNonNegativeInteger(values.rpmLimit) ? (["invalidRpm"] as const) : []),
];

export const buildBulkGenerateKeysRequest = (
  teamId: string,
  values: BulkGenerateKeysFormValues,
): BulkGenerateTeamKeysRequest => ({
  team_id: teamId,
  all_members_without_key: true,
  send_invite_email: values.sendInviteEmail,
  ...(isBlank(values.keyAliasTemplate) ? {} : { key_alias_template: values.keyAliasTemplate.trim() }),
  key_fields: {
    ...(isBlank(values.duration) ? {} : { duration: values.duration.trim() }),
    ...(isBlank(values.maxBudget) ? {} : { max_budget: Number(values.maxBudget) }),
    ...(isBlank(values.tpmLimit) ? {} : { tpm_limit: Number(values.tpmLimit) }),
    ...(isBlank(values.rpmLimit) ? {} : { rpm_limit: Number(values.rpmLimit) }),
  },
});

type CreatedKey = BulkGenerateTeamKeysResponse["created_keys"][number];

export const memberIdsWithoutEmail = (
  members: readonly { user_id: string | null; user_email?: string | null }[],
): string[] =>
  members.flatMap((member) =>
    member.user_id !== null && member.user_id !== DEFAULT_PROXY_ADMIN_USER_ID && (member.user_email ?? "").trim() === ""
      ? [member.user_id]
      : [],
  );

export const keysNotEmailed = (createdKeys: readonly CreatedKey[]): CreatedKey[] =>
  createdKeys.filter((created) => created.email_status === "not_sent");

export const buildCreatedKeysCsv = (createdKeys: BulkGenerateTeamKeysResponse["created_keys"]): string =>
  Papa.unparse(
    createdKeys.map((created) => ({
      user_id: created.user_id,
      key_alias: created.key_alias ?? "",
      key: created.key,
      expires: created.expires ?? "",
      email_status: created.email_status,
      email_not_sent_reason: created.email_not_sent_reason ?? "",
    })),
    { escapeFormulae: true },
  );

export const downloadCreatedKeysCsv = (teamId: string, csv: string): void => {
  const url = window.URL.createObjectURL(new Blob([csv], { type: "text/csv;charset=utf-8;" }));
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = `team_${teamId}_member_keys.csv`;
  document.body.appendChild(anchor);
  anchor.click();
  document.body.removeChild(anchor);
  window.URL.revokeObjectURL(url);
};
