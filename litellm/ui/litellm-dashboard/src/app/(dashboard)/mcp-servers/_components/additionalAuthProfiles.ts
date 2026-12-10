import type { ParseKeys, TFunction } from "i18next";
import { v4 as uuidv4 } from "uuid";
import {
  MCP_OAUTH2_FLOW_M2M,
  TRANSPORT,
  type AdditionalAuthProfile,
  type StaticProfileAuthType,
  type TokenEndpointAuthMethod,
} from "@/components/mcp_tools/types";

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

export type SavedProfile = {
  readonly id: string;
  readonly kind: ProfileKind;
  readonly token_url: string;
  readonly hasScopes: boolean;
  readonly hasAuthMethod: boolean;
};
export type InvalidAdditionalAuth = { readonly kind: "invalid_additional_auth"; readonly profileId: string };
export type ProfileProblem = "id_format" | "id_reserved" | "id_duplicate" | "missing_field" | "secret_required";

export interface AdditionalAuthDraft {
  readonly rowKey: string;
  readonly id: string;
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
const isFresh = ({ saved, kind, id }: AdditionalAuthDraft): boolean =>
  saved === null || saved.kind !== kind || saved.id.toLowerCase() !== id.trim().toLowerCase();

const clientCredentialsProfile = (draft: AdditionalAuthDraft): AdditionalAuthProfile => {
  const scopes = splitScopes(draft.scopes);
  const rawMethod = draft.token_endpoint_auth_method.trim();
  const method = TOKEN_ENDPOINT_AUTH_METHODS.find((candidate) => candidate === rawMethod);
  const saved = isFresh(draft) ? null : draft.saved;
  const clearedMethod = rawMethod === "" && (saved?.hasAuthMethod ?? false);
  return {
    id: draft.id,
    auth_type: "oauth2",
    oauth2_flow: MCP_OAUTH2_FLOW_M2M,
    ...fieldIfSet("client_id", draft.client_id),
    ...fieldIfSet("client_secret", draft.client_secret, "exact"),
    ...fieldIfSet("token_url", draft.token_url),
    ...(scopes.length > 0 ? { scopes: [...scopes] } : {}),
    ...(scopes.length === 0 && (saved?.hasScopes ?? false) ? { scopes: [] } : {}),
    ...(method !== undefined ? { token_endpoint_auth_method: method } : {}),
    ...(method === undefined && clearedMethod ? { token_endpoint_auth_method: null } : {}),
  };
};

interface KindSpec {
  readonly labelKey: ParseKeys;
  readonly authType: AdditionalAuthProfile["auth_type"];
  readonly required: readonly DraftField[];
  readonly toProfile: (draft: AdditionalAuthDraft) => AdditionalAuthProfile;
}

const staticKind = (authType: StaticProfileAuthType, labelKey: ParseKeys): KindSpec => ({
  labelKey,
  authType,
  required: ["authentication_token"],
  toProfile: (d) => ({
    id: d.id,
    auth_type: authType,
    ...fieldIfSet("authentication_token", d.authentication_token, "exact"),
  }),
});

export const KIND_SPECS: Readonly<Record<ProfileKind, KindSpec>> = {
  client_credentials: {
    labelKey: "mcpServers.additionalAuth.kinds.clientCredentials",
    authType: "oauth2",
    required: ["client_id", "client_secret", "token_url"],
    toProfile: clientCredentialsProfile,
  },
  api_key: staticKind("api_key", "mcpTools.authTypes.apiKey"),
  bearer_token: staticKind("bearer_token", "mcpTools.authTypes.bearerToken"),
  basic: staticKind("basic", "mcpTools.authTypes.basic"),
  token: staticKind("token", "mcpTools.authTypes.token"),
  authorization: staticKind("authorization", "mcpTools.authTypes.authorization"),
};

export const profileKindOf = (profile: AdditionalAuthProfile): ProfileKind =>
  PROFILE_KINDS.find((kind) => KIND_SPECS[kind].authType === profile.auth_type) ?? PROFILE_KIND.CLIENT_CREDENTIALS;
export const profilesAllowedFor = (transport: string | undefined, isByok?: boolean | null): boolean =>
  (transport === TRANSPORT.HTTP || transport === TRANSPORT.SSE) && !isByok;

export const draftFromProfile = (profile: AdditionalAuthProfile): AdditionalAuthDraft => {
  const kind = profileKindOf(profile);
  const oauth = profile.auth_type === "oauth2" ? profile : null;
  const tokenUrl = oauth?.token_url ?? "";
  return {
    ...newProfileDraft(),
    id: profile.id,
    saved: {
      id: profile.id,
      kind,
      token_url: tokenUrl,
      hasScopes: (oauth?.scopes?.length ?? 0) > 0,
      hasAuthMethod: oauth?.token_endpoint_auth_method != null,
    },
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
export const sameProfileDrafts = (a: readonly AdditionalAuthDraft[], b: readonly AdditionalAuthDraft[]): boolean =>
  JSON.stringify(a.map(draftToProfile)) === JSON.stringify(b.map(draftToProfile));

export const requiredFields = (draft: AdditionalAuthDraft): readonly DraftField[] => {
  if (isFresh(draft)) return KIND_SPECS[draft.kind].required;
  if (draft.kind !== PROFILE_KIND.CLIENT_CREDENTIALS) return [];
  return draft.token_url.trim() !== draft.saved?.token_url
    ? ["client_id", "client_secret", "token_url"]
    : ["token_url"];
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
export const additionalAuthEntry = (
  drafts: readonly AdditionalAuthDraft[] | null | undefined,
): { readonly additional_auth?: readonly AdditionalAuthProfile[] } =>
  drafts === null || drafts === undefined ? {} : { additional_auth: drafts.map(draftToProfile) };
