import type { ParseKeys, TFunction } from "i18next";
import { v4 as uuidv4 } from "uuid";
import { z } from "zod";
import {
  MCP_OAUTH2_FLOW_M2M,
  TRANSPORT,
  type AdditionalAuthProfile,
  type TokenEndpointAuthMethod,
} from "@/components/mcp_tools/types";
import { ApiError } from "@/lib/http/client";
import { mcpSubmitErrorReason } from "./duplicateServerCheck";

const DEFAULT_PROFILE_ID = "default";
const PROFILE_ID_PATTERN = /^[A-Za-z0-9_-]{1,64}$/;

export const PROFILE_KIND = {
  CLIENT_CREDENTIALS: "client_credentials",
  API_KEY: "api_key",
  BEARER_TOKEN: "bearer_token",
  BASIC: "basic",
  TOKEN: "token",
  AUTHORIZATION: "authorization",
} as const;

export type ProfileKind = (typeof PROFILE_KIND)[keyof typeof PROFILE_KIND];

export const PROFILE_KINDS: readonly ProfileKind[] = Object.values(PROFILE_KIND);

export const TOKEN_ENDPOINT_AUTH_METHODS: readonly TokenEndpointAuthMethod[] = [
  "client_secret_basic",
  "client_secret_post",
];

/** What the server last returned for a profile. Secrets are never part of it. */
export interface SavedProfile {
  readonly kind: ProfileKind;
  readonly token_url: string;
}

export interface AdditionalAuthDraft {
  readonly rowKey: string;
  readonly id: string;
  /** null for a row the admin just added. */
  readonly saved: SavedProfile | null;
  readonly kind: ProfileKind;
  readonly client_id: string;
  readonly client_secret: string;
  readonly token_url: string;
  readonly scopes: string;
  readonly token_endpoint_auth_method: string;
  readonly authentication_token: string;
}

type DraftField = keyof AdditionalAuthDraft;

export type ProfileProblem = "id_format" | "id_reserved" | "id_duplicate" | "missing_field" | "secret_required";

export const newProfileDraft = (): AdditionalAuthDraft => ({
  rowKey: uuidv4(),
  id: "",
  saved: null,
  kind: PROFILE_KIND.CLIENT_CREDENTIALS,
  client_id: "",
  client_secret: "",
  token_url: "",
  scopes: "",
  token_endpoint_auth_method: "",
  authentication_token: "",
});

const fieldIfSet = (key: string, value: string, mode: "trimmed" | "exact" = "trimmed"): Record<string, string> =>
  value.trim() === "" ? {} : { [key]: mode === "trimmed" ? value.trim() : value };

const splitScopes = (scopes: string): readonly string[] => scopes.split(/\s+/).filter((scope) => scope !== "");

/** A row whose stored credential cannot be reused: the server needs every secret again. */
const isFresh = (draft: AdditionalAuthDraft): boolean => draft.saved === null || draft.saved.kind !== draft.kind;

const clientCredentialsProfile = (draft: AdditionalAuthDraft): AdditionalAuthProfile => {
  const scopes = splitScopes(draft.scopes);
  const method = TOKEN_ENDPOINT_AUTH_METHODS.find((candidate) => candidate === draft.token_endpoint_auth_method.trim());
  const fresh = isFresh(draft);
  return {
    id: draft.id,
    auth_type: "oauth2",
    oauth2_flow: MCP_OAUTH2_FLOW_M2M,
    ...fieldIfSet("client_id", draft.client_id),
    ...fieldIfSet("client_secret", draft.client_secret, "exact"),
    ...fieldIfSet("token_url", draft.token_url),
    // A saved row states these even when empty, so clearing them reaches the server.
    ...(scopes.length > 0 || !fresh ? { scopes: [...scopes] } : {}),
    ...(method !== undefined || !fresh ? { token_endpoint_auth_method: method ?? null } : {}),
  };
};

interface KindSpec {
  readonly labelKey: ParseKeys;
  readonly authType: AdditionalAuthProfile["auth_type"];
  readonly required: readonly DraftField[];
  readonly toProfile: (draft: AdditionalAuthDraft) => AdditionalAuthProfile;
}

const staticTokenKind = (
  authType: Exclude<AdditionalAuthProfile["auth_type"], "oauth2">,
  labelKey: ParseKeys,
): KindSpec => ({
  labelKey,
  authType,
  required: ["authentication_token"],
  toProfile: (draft) => ({
    id: draft.id,
    auth_type: authType,
    ...fieldIfSet("authentication_token", draft.authentication_token, "exact"),
  }),
});

export const KIND_SPECS: Readonly<Record<ProfileKind, KindSpec>> = {
  client_credentials: {
    labelKey: "mcpServers.additionalAuth.kinds.clientCredentials",
    authType: "oauth2",
    required: ["client_id", "client_secret", "token_url"],
    toProfile: clientCredentialsProfile,
  },
  api_key: staticTokenKind("api_key", "mcpTools.authTypes.apiKey"),
  bearer_token: staticTokenKind("bearer_token", "mcpTools.authTypes.bearerToken"),
  basic: staticTokenKind("basic", "mcpTools.authTypes.basic"),
  token: staticTokenKind("token", "mcpTools.authTypes.token"),
  authorization: staticTokenKind("authorization", "mcpTools.authTypes.authorization"),
};

export const profileKindOf = (profile: AdditionalAuthProfile): ProfileKind =>
  PROFILE_KINDS.find((kind) => KIND_SPECS[kind].authType === profile.auth_type) ?? PROFILE_KIND.CLIENT_CREDENTIALS;

/** Profiles ride on remote MCP servers only: not stdio, OpenAPI-backed or bring-your-own-key ones. */
export const profilesAllowedFor = (transport: string | undefined, isByok?: boolean | null): boolean =>
  (transport === TRANSPORT.HTTP || transport === TRANSPORT.SSE) && !isByok;

export const draftFromProfile = (profile: AdditionalAuthProfile): AdditionalAuthDraft => {
  const kind = profileKindOf(profile);
  const oauth = profile.auth_type === "oauth2" ? profile : null;
  const tokenUrl = oauth?.token_url ?? "";
  return {
    ...newProfileDraft(),
    id: profile.id,
    saved: { kind, token_url: tokenUrl },
    kind,
    token_url: tokenUrl,
    scopes: (oauth?.scopes ?? []).join(" "),
    token_endpoint_auth_method: oauth?.token_endpoint_auth_method ?? "",
  };
};

export const draftsWithoutSecrets = (drafts: readonly AdditionalAuthDraft[]): readonly AdditionalAuthDraft[] =>
  drafts.map((draft) => ({ ...draft, client_id: "", client_secret: "", authentication_token: "" }));

export const draftToProfile = (draft: AdditionalAuthDraft): AdditionalAuthProfile =>
  KIND_SPECS[draft.kind].toProfile(draft);

/** Compares what would be sent, so a typed-then-erased secret does not count as an edit. */
export const sameProfileDrafts = (a: readonly AdditionalAuthDraft[], b: readonly AdditionalAuthDraft[]): boolean =>
  JSON.stringify(a.map(draftToProfile)) === JSON.stringify(b.map(draftToProfile));

/** Fields the admin must fill in, which the server cannot take from the stored credential. */
export const requiredFields = (draft: AdditionalAuthDraft): readonly DraftField[] => {
  if (isFresh(draft)) return KIND_SPECS[draft.kind].required;
  if (draft.kind !== PROFILE_KIND.CLIENT_CREDENTIALS) return [];
  const tokenUrlChanged = draft.token_url.trim() !== draft.saved?.token_url;
  return tokenUrlChanged ? ["client_id", "client_secret", "token_url"] : ["token_url"];
};

export const profileProblem = (
  draft: AdditionalAuthDraft,
  drafts: readonly AdditionalAuthDraft[],
): ProfileProblem | null => {
  if (!PROFILE_ID_PATTERN.test(draft.id)) return "id_format";
  if (draft.id.toLowerCase() === DEFAULT_PROFILE_ID) return "id_reserved";
  if (drafts.filter((other) => other.id.toLowerCase() === draft.id.toLowerCase()).length > 1) return "id_duplicate";
  const missing = requiredFields(draft).some((field) => String(draft[field]).trim() === "");
  if (!missing) return null;
  return isFresh(draft) ? "missing_field" : "secret_required";
};

export interface InvalidAdditionalAuth {
  readonly kind: "invalid_additional_auth";
  readonly profileId: string;
}

export const invalidAdditionalAuth = (
  drafts: readonly AdditionalAuthDraft[] | null | undefined,
): InvalidAdditionalAuth | null => {
  const invalid = (drafts ?? []).find((draft) => profileProblem(draft, drafts ?? []) !== null);
  return invalid === undefined ? null : { kind: "invalid_additional_auth", profileId: invalid.id };
};

export const invalidProfileMessage = (profileId: string, t: TFunction): string =>
  profileId === ""
    ? t("mcpServers.additionalAuth.errors.missingProfileId")
    : t("mcpServers.additionalAuth.errors.invalidProfile", { id: profileId });

/** null or undefined leaves the server's profiles alone; an empty list removes them all. */
export const additionalAuthEntry = (
  drafts: readonly AdditionalAuthDraft[] | null | undefined,
): { readonly additional_auth?: readonly AdditionalAuthProfile[] } =>
  drafts === null || drafts === undefined ? {} : { additional_auth: drafts.map(draftToProfile) };

const grantConflictBody = z.object({
  detail: z.object({ grants: z.array(z.object({ kind: z.string(), name: z.string() })) }),
});

/** Why a save or delete failed. A 409 over a profile or server that keys or teams still use also names them. */
export const submitFailureReason = (error: unknown, t: TFunction): string => {
  const reason = mcpSubmitErrorReason(error);
  const conflict = error instanceof ApiError && error.status === 409 ? grantConflictBody.safeParse(error.body) : null;
  if (!conflict?.success) return reason;
  const holders = conflict.data.detail.grants.map(({ kind, name }) => `${kind} ${name}`).join(", ");
  return reason.includes(holders) ? reason : `${reason} ${t("mcpServers.additionalAuth.errors.heldBy", { holders })}`;
};
