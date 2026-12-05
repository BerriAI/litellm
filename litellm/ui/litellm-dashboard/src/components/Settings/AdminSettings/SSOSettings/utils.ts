import type { SSOSettingsValues } from "@/app/(dashboard)/hooks/sso/useSSOSettings";

const authentikPaths = {
  generic_authorization_endpoint: "/application/o/authorize/",
  generic_token_endpoint: "/application/o/token/",
  generic_userinfo_endpoint: "/application/o/userinfo/",
} as const;

type AuthentikEndpoints = Record<keyof typeof authentikPaths, string>;

export const getAuthentikOrigin = (value: string | undefined): string | undefined => {
  if (!value || !/^https:\/\//i.test(value.trim())) return undefined;
  try {
    const url = new URL(value.trim());
    if (url.protocol === "https:" && url.href === url.origin + "/") return url.origin;
  } catch {
    return undefined;
  }
  return undefined;
};

export const getAuthentikEndpoints = (origin: string): AuthentikEndpoints => ({
  generic_authorization_endpoint: origin + authentikPaths.generic_authorization_endpoint,
  generic_token_endpoint: origin + authentikPaths.generic_token_endpoint,
  generic_userinfo_endpoint: origin + authentikPaths.generic_userinfo_endpoint,
});

const detectAuthentikOrigin = (values: Partial<Pick<SSOSettingsValues, keyof AuthentikEndpoints>>) => {
  try {
    const endpoint = values.generic_authorization_endpoint;
    const origin = endpoint ? getAuthentikOrigin(new URL(endpoint).origin) : undefined;
    if (!origin) return undefined;
    const expected = getAuthentikEndpoints(origin);
    return Object.entries(expected).every(([key, url]) => values[key as keyof AuthentikEndpoints] === url)
      ? origin
      : undefined;
  } catch {
    return undefined;
  }
};

export const getAuthentikFormFields = (
  provider: string | null,
  values: Partial<Pick<SSOSettingsValues, keyof AuthentikEndpoints | "generic_client_id" | "generic_client_secret">>,
) => {
  const origin = provider === "authentik" ? detectAuthentikOrigin(values) : undefined;
  if (!origin) return {};
  return {
    authentik_origin: origin,
    generic_client_secret: "",
    authentik_saved_client:
      values.generic_client_id && values.generic_client_secret ? { origin, id: values.generic_client_id } : undefined,
  };
};

export const supportsGenericMappings = (provider: string | undefined): boolean =>
  provider === "okta" || provider === "generic" || provider === "authentik";

export const normalizeSSOProviderFields = <
  T extends {
    sso_provider?: string;
    authentik_origin?: string;
    authentik_saved_client?: { origin: string; id: string };
    generic_scope?: string;
    generic_client_secret?: string;
  },
>(
  values: T,
) => {
  const { authentik_origin, authentik_saved_client, ...rest } = values;
  if (rest.sso_provider !== "authentik") return rest;
  const origin = getAuthentikOrigin(authentik_origin);
  return {
    ...rest,
    sso_provider: "generic",
    ...(origin ? getAuthentikEndpoints(origin) : {}),
    generic_scope: rest.generic_scope?.trim() || "openid profile email",
    generic_client_secret: rest.generic_client_secret?.trim() ? rest.generic_client_secret : undefined,
  };
};

/**
 * Processes SSO settings form values and transforms them into the payload format expected by the API
 * Handles role mappings transformation and field extraction
 */
export const processSSOSettingsPayload = (formValues: Record<string, any>): Record<string, any> => {
  const {
    proxy_admin_teams,
    admin_viewer_teams,
    internal_user_teams,
    internal_viewer_teams,
    default_role,
    group_claim,
    use_role_mappings,
    use_team_mappings,
    team_ids_jwt_field,
    ...rest
  } = formValues;

  const payload: any = {
    ...normalizeSSOProviderFields(rest),
  };

  if (typeof payload.saml_allow_unsolicited === "boolean") {
    payload.saml_allow_unsolicited = payload.saml_allow_unsolicited ? "true" : "false";
  }

  // Add role mappings only if use_role_mappings is checked AND provider supports role mappings
  const provider = rest.sso_provider;
  if (use_role_mappings && supportsGenericMappings(provider)) {
    // Helper function to split comma-separated string into array
    const splitTeams = (teams: string | undefined): string[] => {
      if (!teams || teams.trim() === "") return [];
      return teams
        .split(",")
        .map((team) => team.trim())
        .filter((team) => team.length > 0);
    };

    // Map default role display values to backend values
    const defaultRoleMapping: Record<string, string> = {
      internal_user_viewer: "internal_user_viewer",
      internal_user: "internal_user",
      proxy_admin_viewer: "proxy_admin_viewer",
      proxy_admin: "proxy_admin",
    };

    payload.role_mappings = {
      provider: "generic",
      group_claim,
      default_role: defaultRoleMapping[default_role] || "internal_user",
      roles: {
        proxy_admin: splitTeams(proxy_admin_teams),
        proxy_admin_viewer: splitTeams(admin_viewer_teams),
        internal_user: splitTeams(internal_user_teams),
        internal_user_viewer: splitTeams(internal_viewer_teams),
      },
    };
  }

  // Add team mappings only if use_team_mappings is checked AND provider supports team mappings
  if (use_team_mappings && supportsGenericMappings(provider)) {
    payload.team_mappings = {
      team_ids_jwt_field: team_ids_jwt_field,
    };
  }

  return payload;
};

const isEmptySSOValue = (value: unknown): boolean => value === undefined || value === null || value === "";

// An unchecked saml_allow_unsolicited is the same as never having set it
const comparableSSOValue = (key: string, value: unknown): unknown =>
  isEmptySSOValue(value) || (key === "saml_allow_unsolicited" && value === "false") ? undefined : value;

// /update/sso_settings is a PATCH: send only the fields that changed, with null for the ones that were emptied
export const diffSSOSettingsPayload = (
  before: Record<string, unknown>,
  after: Record<string, unknown>,
): Record<string, unknown> =>
  Object.fromEntries(
    [...new Set([...Object.keys(before), ...Object.keys(after)])]
      .filter(
        (key) =>
          JSON.stringify(comparableSSOValue(key, before[key])) !== JSON.stringify(comparableSSOValue(key, after[key])),
      )
      .map((key) => [key, isEmptySSOValue(after[key]) ? null : after[key]]),
  );

export const CLEARED_SSO_SETTINGS = {
  google_client_id: null,
  google_client_secret: null,
  microsoft_client_id: null,
  microsoft_client_secret: null,
  microsoft_tenant: null,
  generic_client_id: null,
  generic_client_secret: null,
  generic_authorization_endpoint: null,
  generic_token_endpoint: null,
  generic_userinfo_endpoint: null,
  generic_scope: null,
  saml_idp_metadata_url: null,
  saml_idp_metadata_xml: null,
  saml_sp_entity_id: null,
  saml_allow_unsolicited: null,
  proxy_base_url: null,
  user_email: null,
  ui_access_mode: null,
  role_mappings: null,
  team_mappings: null,
} as const;

// Determine the SSO provider based on the configuration
export const detectSSOProvider = (values: Partial<SSOSettingsValues>): string | null => {
  if (values.google_client_id) return "google";
  if (values.microsoft_client_id) return "microsoft";
  if (values.generic_client_id) {
    if (detectAuthentikOrigin(values)) return "authentik";
    // Check if it looks like Okta/Auth0 based on endpoints
    if (
      values.generic_authorization_endpoint?.includes("okta") ||
      values.generic_authorization_endpoint?.includes("auth0")
    ) {
      return "okta";
    }
    return "generic";
  }
  if (values.saml_idp_metadata_url || values.saml_idp_metadata_xml) return "saml";
  return null;
};
