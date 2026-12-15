import type { AgentFormValues } from "./AgentFormKit";
import type { ChangeRequest } from "@/components/networking";

export const PROPOSABLE_FIELDS = [
  "agent_name",
  "agent_card_params",
  "litellm_params",
  "static_headers",
  "extra_headers",
] as const;

export type ProposableField = (typeof PROPOSABLE_FIELDS)[number];

const REVIEW_FIELDS = [
  ...PROPOSABLE_FIELDS,
  "enabled",
  "execution_mode",
  "access_group_ids",
  "tpm_limit",
  "rpm_limit",
  "session_tpm_limit",
  "session_rpm_limit",
] as const;

type ReviewField = (typeof REVIEW_FIELDS)[number];
export type FieldChange = { field: ReviewField; before: unknown; after: unknown; hidden?: boolean };

type LiveAgent = Partial<Record<ReviewField, unknown>>;

const canonical = (value: unknown, ignoreNulls: boolean): string => {
  const text = JSON.stringify(value ?? null, (_, child) =>
    child && typeof child === "object" && !Array.isArray(child)
      ? Object.fromEntries(
          Object.entries(child)
            .filter(([, grandchild]) => !ignoreNulls || grandchild != null)
            .sort(([a], [b]) => (a < b ? -1 : 1)),
        )
      : child,
  );
  return text === "{}" ? "null" : text;
};

const REDACTED_VALUE = "REDACTED_BY_LITELM";
export const hasHiddenDestination = (proposal: ChangeRequest) => {
  if (!proposal.is_create) return false;
  const card = proposal.config?.agent_card_params;
  return !!card && typeof card === "object" && "url" in card && card.url === REDACTED_VALUE;
};

const SECRET_FIELDS: readonly ReviewField[] = ["litellm_params", "static_headers", "extra_headers"];
const holdsRedaction = (value: unknown): boolean => JSON.stringify(value ?? null).includes(`"${REDACTED_VALUE}"`);

const editableFields = (source: unknown, keys: readonly string[]) =>
  Object.fromEntries(
    Object.entries(source ?? {}).filter(
      ([key, value]) => keys.includes(key) && value != null && !holdsRedaction(value),
    ),
  );

const editableParams = ["model", "cost_per_query", "input_cost_per_token", "output_cost_per_token"];

export const proposalDraft = (proposal: ChangeRequest, live?: LiveAgent): AgentFormValues => {
  const team = proposal.team_id ? { team_id: proposal.team_id } : {};
  // The snapshot is a full configuration. Replaying it over a newer version could undo another edit.
  if (!proposal.config || proposal.out_of_date) return team;
  const params = proposal.config.litellm_params;
  // A cleared parameter is absent from the stored snapshot. Resetting the form must clear it too.
  const cleared = Object.entries(live?.litellm_params ?? {})
    .filter(([key, value]) => editableParams.includes(key) && value != null && !holdsRedaction(value))
    .filter(([key]) => params == null || (typeof params === "object" && !(key in params)));
  const card = proposal.config.agent_card_params;
  const capabilities = card && typeof card === "object" && "capabilities" in card ? card.capabilities : undefined;
  // The proxy substitutes its own URL and hides credentials. Neither can be copied into a draft.
  return {
    ...team,
    ...editableFields(proposal.config, ["agent_name"]),
    ...editableFields(card, [
      "name",
      "description",
      "version",
      "protocolVersion",
      "skills",
      "iconUrl",
      "documentationUrl",
      "supportsAuthenticatedExtendedCard",
    ]),
    ...(capabilities && typeof capabilities === "object" && !("streaming" in capabilities)
      ? { streaming: false }
      : editableFields(capabilities, ["streaming"])),
    ...(proposal.is_create &&
      editableFields(proposal.config.litellm_params, [
        "guardrails",
        "require_trace_id_on_calls_to_agent",
        "require_trace_id_on_calls_by_agent",
        "max_iterations",
        "max_budget_per_session",
      ])),
    ...Object.fromEntries(cleared.map(([key]) => [key, ""])),
    ...editableFields(params, editableParams),
  };
};

const sameValue = (a: unknown, b: unknown, ignoreNulls = false): boolean =>
  canonical(a, ignoreNulls) === canonical(b, ignoreNulls);

const sensitiveKey =
  /header|password|secret|key|token|auth|cookie|credential|access|private|certificate|fingerprint|tenancy/i;
const tokenSettings = new Set([
  "input_cost_per_token",
  "output_cost_per_token",
  "cache_read_input_token_cost",
  "cache_creation_input_token_cost",
  "max_tokens",
  "max_input_tokens",
  "max_output_tokens",
  "max_completion_tokens",
]);

const maskCredentials = (key: string, value: unknown): unknown => {
  if (key === "supportsAuthenticatedExtendedCard" && typeof value === "boolean") return value;
  if (value == null || (typeof value === "number" && tokenSettings.has(key))) return value;
  return sensitiveKey.test(key) ? REDACTED_VALUE : value;
};

const reviewValue = (field: ReviewField, value: unknown): unknown => {
  if (value == null) return null;
  if (field === "static_headers" || field === "extra_headers") {
    return Object.keys(value).length ? REDACTED_VALUE : null;
  }
  if (field !== "litellm_params" && field !== "agent_card_params") return value;
  return JSON.parse(JSON.stringify(value, maskCredentials));
};

export const diffProposal = (config: ChangeRequest["config"], live: LiveAgent | null): FieldChange[] =>
  config === null
    ? []
    : REVIEW_FIELDS.flatMap((field) => {
        // The proxy always returns null for proposed static headers, even when they are set.
        if (field === "static_headers" && config[field] == null) return [];
        if (!PROPOSABLE_FIELDS.some((key) => key === field) && (!live || !(field in config))) return [];
        const before = reviewValue(field, live?.[field]);
        const after = reviewValue(field, config[field]);
        const same = sameValue(before, after, field === "agent_card_params");
        const redacted = SECRET_FIELDS.includes(field) && holdsRedaction(before) && holdsRedaction(after);
        return same && !redacted ? [] : [{ field, before, after, hidden: (same && redacted) || undefined }];
      });

export type ProposalKind = "create" | "update" | "delete";

export const proposalKind = (proposal: ChangeRequest): ProposalKind => {
  if (proposal.config === null) return "delete";
  return proposal.is_create ? "create" : "update";
};

export const proposalAgentName = (proposal: ChangeRequest, live: { agent_name?: unknown } | undefined): string => {
  const proposed = proposal.config?.agent_name;
  const proposedName = typeof proposed === "string" ? proposed : "";
  const liveName = typeof live?.agent_name === "string" ? live.agent_name : "";
  return proposedName || liveName || proposal.resource_id;
};

export const canProposeRole = (role: string | undefined): boolean =>
  role === "Internal User" || role === "internal_user";

const dropUnset = (value: unknown): unknown => {
  if (Array.isArray(value)) return value.length > 0 ? value.map(dropUnset) : undefined;
  if (value !== null && typeof value === "object") {
    const kept = Object.entries(value)
      .map(([key, child]) => [key, dropUnset(child)] as const)
      .filter(([, child]) => child !== undefined);
    return kept.length > 0 ? Object.fromEntries(kept) : undefined;
  }
  return value === "" || value === false || value === null ? undefined : value;
};

export const proposalChange = (payload: Record<string, unknown>, live?: LiveAgent): Record<string, unknown> =>
  Object.fromEntries(
    PROPOSABLE_FIELDS.filter((field) => field in payload).flatMap<[string, unknown]>((field) => {
      if (!live) return [[field, payload[field]]];
      if (field === "agent_card_params") {
        const card = live[field] as Record<string, unknown> | undefined;
        const edits = Object.entries((payload[field] ?? {}) as Record<string, unknown>).filter(
          ([key, value]) => !sameValue(dropUnset(card?.[key]), dropUnset(value)),
        );
        return edits.length ? [["agent_card_patch", Object.fromEntries(edits)]] : [];
      }
      if (field === "litellm_params") {
        const params = live[field] as Record<string, unknown> | undefined;
        const edits = Object.entries((payload[field] ?? {}) as Record<string, unknown>).filter(
          ([key, value]) => !sameValue(params?.[key], value),
        );
        return edits.length ? [["litellm_params_patch", Object.fromEntries(edits)]] : [];
      }
      return sameValue(dropUnset(live[field]), dropUnset(payload[field])) ? [] : [[field, payload[field]]];
    }),
  );
