import type { components } from "./controlPlaneSchema";

type Schema = components["schemas"];
export type FleetKeyUpdate = Omit<Schema["FleetKeyPut"], "models"> & Partial<Pick<Schema["FleetKeyPut"], "models">>;
export type ControlPlanePrincipal = Schema["PrincipalResponse"];
export type ControlPlaneDataplane = Schema["DataplaneResponse"];
export type ControlPlaneDataplaneInput = Schema["DataplaneSpec"];
export type ControlPlaneRoleInput = Schema["RoleSpec"];

export type FleetDriftKind = "team" | "model" | "key";
export type FleetDriftState = "in_sync" | "drifted" | "missing" | "pending" | "error" | "unmanaged";
export type FleetDriftItem = {
  kind: FleetDriftKind;
  dataplane_id: string;
  regional_id: string;
  name: string | null;
  fleet_id: string | null;
  state: FleetDriftState;
  fields: string[];
  error: string | null;
};
export type FleetDriftReport = {
  items: FleetDriftItem[];
  partial: boolean;
  unreachable: Schema["UnreachableDataplane"][];
};

export const controlPlaneSessionKey = (prefix: string) => `litellm_control_plane_session:${prefix}`;

export async function discoverControlPlane() {
  const response = await fetch("/litellm/.well-known/litellm-ui-config", {
    headers: { Accept: "application/json" },
    credentials: "omit",
    redirect: "error",
  });
  if (response.status === 404) return null;
  if (!response.ok) throw new ControlPlaneError(response.status, "UI discovery failed.");
  const data: unknown = await response.json();
  if (!isRecord(data) || data.mode !== "control_plane_api") return null;
  const rootPath = typeof data.server_root_path === "string" ? data.server_root_path.replace(/\/$/, "") : "";
  const routePrefix = data.control_plane_api_prefix;
  const hasInvalidRootPath = rootPath && !safePrefix(rootPath);
  const isValidRoutePrefix = typeof routePrefix === "string" && (routePrefix === "" || safePrefix(routePrefix));
  if (hasInvalidRootPath || !isValidRoutePrefix) {
    throw new Error("The control plane API prefix is not a same-origin path.");
  }
  return {
    prefix: `${rootPath}${routePrefix}`,
    rootPath,
    version: typeof data.litellm_version === "string" ? data.litellm_version : null,
    disabled: "admin_ui_disabled" in data && data.admin_ui_disabled === true,
  };
}

function safePrefix(prefix: string): boolean {
  const segments = prefix.split("/").slice(1);
  const pathSegment = /^(?:[a-zA-Z0-9._~!$&'()*+,;=:@-]|(?=[^\p{ASCII}])[\p{L}\p{M}\p{N}\p{P}\p{S}])+$/u;
  return (
    prefix.startsWith("/") &&
    segments.length > 0 &&
    segments.every((segment) => pathSegment.test(segment) && segment !== "." && segment !== "..")
  );
}

export function controlPlaneResourceSegment(value: string) {
  const isDotSegment = value === "." || value === "..";
  if (!value || isDotSegment || /[/\\%]/.test(value)) {
    throw new Error("Invalid control plane resource identifier.");
  }
  return encodeURIComponent(value);
}

const segment = controlPlaneResourceSegment;

export class ControlPlaneError extends Error {
  constructor(
    public readonly status: number,
    message: string,
    public readonly problemType?: string,
    public readonly conflicts: readonly Schema["ModelAdoptionConflict"][] = [],
  ) {
    super(`${status}: ${message}`);
  }
}

export const hasScope = (principal: ControlPlanePrincipal, scope: string) => principal.scopes.includes(scope);

export const hasDataplane = (principal: ControlPlanePrincipal, id: string) =>
  principal.dataplanes === null || principal.dataplanes.includes(id);

const isRecord = (value: unknown): value is Record<string, unknown> => typeof value === "object" && value !== null;

function isDataplaneConflict(value: unknown): value is Schema["ModelAdoptionConflict"] {
  return isRecord(value) && typeof value.dataplane_id === "string" && typeof value.reason === "string";
}

export function controlPlaneApi(prefix: string, accessToken?: string, onSessionExpired?: () => void) {
  if (prefix !== "" && !safePrefix(prefix)) throw new Error("The control plane API prefix is not a same-origin path.");

  async function request<T>(path: string, method = "GET", body?: object, query?: URLSearchParams): Promise<T> {
    const search = query?.toString();
    const options: RequestInit = {
      method,
      headers: {
        Accept: "application/json",
        ...(accessToken ? { Authorization: `Bearer ${accessToken}` } : {}),
        ...(body === undefined ? {} : { "Content-Type": "application/json" }),
      },
      body: body === undefined ? undefined : JSON.stringify(body),
      cache: "no-store",
      credentials: "omit",
      redirect: "error",
    };
    const response = await fetch(`${prefix}${path}${search ? `?${search}` : ""}`, options);
    if (!response.ok) {
      if (response.status === 401 && accessToken && !response.headers.has("X-LiteLLM-Dataplane")) {
        onSessionExpired?.();
      }
      const error: unknown = await response.json().catch(() => null);
      const detail = isRecord(error) && typeof error.detail === "string" ? error.detail : response.statusText;
      const problemType = isRecord(error) && typeof error.type === "string" ? error.type : undefined;
      const conflicts: unknown = isRecord(error) ? error.conflicts : undefined;
      throw new ControlPlaneError(
        response.status,
        detail || "Request failed",
        problemType,
        Array.isArray(conflicts) ? conflicts.filter(isDataplaneConflict) : [],
      );
    }
    return response.status === 204 ? (undefined as T) : response.json();
  }

  return {
    login: (username: string, password: string) =>
      request<Schema["SessionTokenResponse"]>("/auth/login", "POST", { username, password }),
    me: () => request<ControlPlanePrincipal>("/auth/me"),
    dataplanes: () => request<Schema["DataplaneListResponse"]>("/dataplanes"),
    health: (id: string) => request<Schema["DataplaneHealthResponse"]>(`/dataplanes/${segment(id)}/health`),
    models: () => request<Schema["FleetModelsResponse"]>("/fleet/models"),
    managedModels: () => request<Schema["FleetModelSummary"][]>("/fleet/models/managed"),
    modelDesired: (id: string) => request<Schema["FleetModelDetail"]>(`/fleet/models/${segment(id)}/desired`),
    modelStatus: (id: string) => request<Schema["FleetModelStatus"]>(`/fleet/models/${segment(id)}/status`),
    saveModel: (id: string, data: Schema["FleetModelPut"]) =>
      request<Schema["ManagedFleetModel"]>(`/fleet/models/${segment(id)}`, "PUT", data),
    defineModel: (id: string, data: Schema["FleetModelPut"]) =>
      request<Schema["ManagedFleetModel"]>(
        `/fleet/models/${segment(id)}`,
        "PUT",
        data,
        new URLSearchParams({ create_only: "true" }),
      ),
    adoptModel: (data: Schema["FleetModelAdoption"]) =>
      request<Schema["ManagedFleetModel"]>("/fleet/models/adopt", "POST", data),
    managedKeys: () => request<Schema["FleetKeySummary"][]>("/fleet/keys"),
    keyDesired: (id: string) => request<Schema["FleetKeyDetail"]>(`/fleet/keys/${segment(id)}/desired`),
    keyStatus: (id: string) => request<Schema["FleetKeyStatus"]>(`/fleet/keys/${segment(id)}/status`),
    saveKey: (id: string, data: FleetKeyUpdate) =>
      request<Schema["ManagedFleetKey"]>(`/fleet/keys/${segment(id)}`, "PUT", data),
    adoptKey: (data: Schema["FleetKeyAdoption"]) =>
      request<Schema["ManagedFleetKey"]>("/fleet/keys/adopt", "POST", data),
    teams: () => request<Schema["FleetTeamsResponse"]>("/fleet/teams"),
    drift: () => request<FleetDriftReport>("/fleet/drift"),
    usageSummary: (query?: URLSearchParams) =>
      request<Schema["UsageSummaryResponse"]>("/usage/summary", "GET", undefined, query),
    usageDaily: (query?: URLSearchParams) =>
      request<Schema["DailyUsageResponse"]>("/usage/daily", "GET", undefined, query),
    usageTop: (query?: URLSearchParams) => request<Schema["TopUsageResponse"]>("/usage/top", "GET", undefined, query),
    roles: () => request<Schema["RoleListResponse"]>("/roles"),
    audit: (query?: URLSearchParams) => request<Schema["AuditListResponse"]>("/audit", "GET", undefined, query),
    saveDataplane: (id: string, data: ControlPlaneDataplaneInput) =>
      request<Schema["DataplaneResponse"]>(`/dataplanes/${segment(id)}`, "PUT", data),
    deleteDataplane: (id: string) => request<void>(`/dataplanes/${segment(id)}`, "DELETE"),
    saveRole: (name: string, data: ControlPlaneRoleInput) =>
      request<Schema["RoleResponse"]>(`/roles/${segment(name)}`, "PUT", data),
    deleteRole: (name: string) => request<void>(`/roles/${segment(name)}`, "DELETE"),
  };
}

export type ControlPlaneApi = ReturnType<typeof controlPlaneApi>;
