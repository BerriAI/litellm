import { backgroundFetchClient } from "./api";
import { ApiError } from "./client";

export type WorkspaceState = "running" | "stopped" | "user_removed";

export interface WorkspaceTeam {
  id: string;
  alias: string;
}

export interface WorkspaceUsage {
  spend: number;
  budget?: number;
  teamSpend?: number;
  teamBudget?: number;
}

export interface Workspace {
  id: string;
  user_id: string;
  email?: string | null;
  team_id?: string | null;
  team_alias?: string | null;
  state: WorkspaceState;
  created_at: number;
  started_at?: number | null;
  last_active_at?: number | null;
  stopped_reason?: string | null;
}

export interface GitCredential {
  host: string;
  username: string;
  source: string;
  updatedAt: number;
}

export interface WorkspaceMachine {
  name: string;
  state: "running" | "stopped";
  created_at: number;
  last_active_at: number;
}

export interface WorkspaceMe {
  user: { id: string; email?: string | null; admin: boolean };
  teams: WorkspaceTeam[];
  workspace?: Workspace;
  ready: boolean;
  usage?: WorkspaceUsage;
  git: { credentials: GitCredential[]; github: boolean };
  machines?: WorkspaceMachine[];
}

export interface AdminWorkspace extends Workspace {
  sessions?: number;
  usage?: WorkspaceUsage;
}

export interface GithubDeviceFlow {
  device_code: string;
  user_code: string;
  verification_uri: string;
  interval: number;
  expires_in: number;
}

interface Ticket {
  workspacesUrl: string;
  ticket: string;
  expiresAt: number;
}

const TICKET_REUSE_MARGIN_MS = 15_000;

export const requestWorkspacesTicket = async (): Promise<Ticket> => {
  const { data } = await backgroundFetchClient.GET("/workspaces/ticket");
  if (!data) throw new ApiError("Workspaces ticket was empty", 502, null);
  return {
    workspacesUrl: data.workspaces_url,
    ticket: data.ticket,
    expiresAt: Date.now() + data.expires_in * 1000,
  };
};

export const isWorkspacesUnconfigured = (error: unknown): boolean => error instanceof ApiError && error.status === 404;

const errorReason = (body: unknown): string | null => {
  if (!body || typeof body !== "object" || !("error" in body)) return null;
  return typeof body.error === "string" ? body.error : null;
};

export interface WorkspacesService {
  me(): Promise<WorkspaceMe>;
  start(teamId?: string): Promise<void>;
  stop(): Promise<void>;
  saveGitToken(input: { host: string; username?: string; token: string }): Promise<void>;
  removeGitCredential(host: string): Promise<void>;
  deleteMachine(name: string): Promise<void>;
  githubStart(): Promise<GithubDeviceFlow>;
  githubPoll(deviceCode: string): Promise<{ status: string }>;
  list(): Promise<AdminWorkspace[]>;
  act(id: string, action: "stop" | "release" | "delete"): Promise<void>;
  enterUrl(): Promise<string>;
}

export const createWorkspacesService = (
  requestTicket: () => Promise<Ticket> = requestWorkspacesTicket,
): WorkspacesService => {
  let cached: Ticket | undefined;

  const ticket = async (): Promise<Ticket> => {
    if (!cached || cached.expiresAt - Date.now() < TICKET_REUSE_MARGIN_MS) cached = await requestTicket();
    return cached;
  };

  const call = async <T>(method: "GET" | "POST" | "DELETE", path: string, body?: unknown): Promise<T> => {
    const current = await ticket();
    const response = await fetch(`${current.workspacesUrl}/_ws/api${path}`, {
      method,
      headers: {
        Authorization: `Bearer ${current.ticket}`,
        ...(body === undefined ? {} : { "Content-Type": "application/json" }),
      },
      body: body === undefined ? undefined : JSON.stringify(body),
    });
    const parsed: unknown = await response.json().catch(() => null);
    if (!response.ok) {
      const reason = errorReason(parsed) ?? `HTTP ${response.status}`;
      throw new ApiError(reason, response.status, parsed);
    }
    return parsed as T;
  };

  return {
    me: () => call<WorkspaceMe>("GET", "/me"),
    start: async (teamId) => {
      await call("POST", "/workspace/start", teamId ? { team_id: teamId } : {});
    },
    stop: async () => {
      await call("POST", "/workspace/stop", {});
    },
    saveGitToken: async (input) => {
      await call("POST", "/git/token", input);
    },
    removeGitCredential: async (host) => {
      await call("DELETE", `/git/${encodeURIComponent(host)}`);
    },
    deleteMachine: async (name) => {
      await call("DELETE", `/machines/${encodeURIComponent(name)}`);
    },
    githubStart: () => call<GithubDeviceFlow>("POST", "/git/github/start", {}),
    githubPoll: (deviceCode) => call<{ status: string }>("POST", "/git/github/poll", { device_code: deviceCode }),
    list: async () => (await call<{ workspaces: AdminWorkspace[] }>("GET", "/workspaces")).workspaces,
    act: async (id, action) => {
      await call("POST", `/workspaces/${id}/${action}`, {});
    },
    enterUrl: async () => {
      const fresh = await requestTicket();
      return `${fresh.workspacesUrl}/_ws/enter?ticket=${encodeURIComponent(fresh.ticket)}`;
    },
  };
};
