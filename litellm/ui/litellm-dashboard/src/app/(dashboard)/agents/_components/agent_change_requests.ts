import type { ChangeRequest } from "@/components/networking";

export const PROPOSABLE_FIELDS = [
  "agent_name",
  "agent_card_params",
  "litellm_params",
  "static_headers",
  "extra_headers",
] as const;

export type ProposableField = (typeof PROPOSABLE_FIELDS)[number];

export type FieldChange = { field: ProposableField; before: unknown; after: unknown; hidden?: boolean };

type LiveAgent = Partial<Record<ProposableField, unknown>>;

const canonical = (value: unknown): string => {
  const text = JSON.stringify(value ?? null, (_, child) =>
    child && typeof child === "object" && !Array.isArray(child)
      ? Object.fromEntries(
          Object.entries(child)
            .filter(([, grandchild]) => grandchild != null)
            .sort(([a], [b]) => (a < b ? -1 : 1)),
        )
      : child,
  );
  return text === "{}" ? "null" : text;
};

const REDACTED_VALUE = "REDACTED_BY_LITELM";
const SECRET_FIELDS: readonly ProposableField[] = ["litellm_params", "static_headers"];
const holdsRedaction = (value: unknown): boolean => JSON.stringify(value ?? null).includes(`"${REDACTED_VALUE}"`);

const sameValue = (a: unknown, b: unknown): boolean => canonical(a) === canonical(b);

const withoutListOnlyKeys = (field: ProposableField, value: unknown): unknown => {
  if (field !== "litellm_params" || value === null || typeof value !== "object") return value;
  const { is_public: _listOnly, ...stored } = value as Record<string, unknown>;
  return stored;
};

export const diffProposal = (config: ChangeRequest["config"], live: LiveAgent | null): FieldChange[] =>
  config === null
    ? []
    : PROPOSABLE_FIELDS.flatMap((field) => {
        const [before, after] = [withoutListOnlyKeys(field, live?.[field] ?? null), config[field] ?? null];
        const same = sameValue(before, after);
        const redacted = SECRET_FIELDS.includes(field) && holdsRedaction(before) && holdsRedaction(after);
        return same && !redacted ? [] : [{ field, before, after, hidden: (same && redacted) || undefined }];
      });

export type ProposalKind = "create" | "update" | "delete";

export const proposalKind = (proposal: ChangeRequest, liveAgentIds: ReadonlySet<string>): ProposalKind => {
  if (proposal.config === null) return "delete";
  return liveAgentIds.has(proposal.resource_id) ? "update" : "create";
};

export const proposalAgentName = (
  proposal: ChangeRequest,
  live: { agent_name?: string | null } | undefined,
): string => {
  const proposed = proposal.config?.agent_name;
  const proposedName = typeof proposed === "string" ? proposed : "";
  return proposedName || live?.agent_name || proposal.resource_id;
};
