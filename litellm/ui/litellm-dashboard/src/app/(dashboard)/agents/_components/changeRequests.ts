import { useInfiniteQuery, useMutation, useQueries, useQuery, useQueryClient } from "@tanstack/react-query";
import { useRef } from "react";
import { useTranslation } from "react-i18next";
import { z } from "zod";
import useAuthorized from "@/app/(dashboard)/hooks/useAuthorized";
import type { Team } from "@/components/key_team_helpers/key_list";
import { apiClient, teamListCall } from "@/components/networking";
import { ApiError } from "@/lib/http/client";
import { toast } from "@/lib/toast";
import type { EditableAgent, Proposal } from "./proposalDraft";

// Written by hand while the routes are hidden from the generated API schema.
export type ChangeStatus = "proposed" | "rejected" | "withdrawn" | "deployed";
type ChangeKind =
  | "baseline"
  | "admin_create"
  | "admin_edit"
  | "delete"
  | "rollback"
  | "proposal_create"
  | "proposal_edit";

export interface ChangeSummary {
  id: string;
  resource_id: string;
  team_id: string | null;
  kind: ChangeKind;
  made_from: number | null;
  version: number | null;
  restored_from: number | null;
  status: ChangeStatus;
  created_by: string;
  created_at: string;
  decided_by: string | null;
}

/** A list row also carries the agent's name: null for an agent not approved yet, or a deleted one. */
type ListedChange = ChangeSummary & { agent_name: string | null };

interface ChangePage {
  items: ListedChange[];
  next_cursor: string | null;
}

export type AgentName = { agent_id: string; agent_name: string };
export type TeamName = { team_id: string; team_alias?: string | null };

/** Which words say where a change stands. `newest` is the agent's current version, left out where that is not known. */
export function stateKey(row: Pick<ChangeSummary, "status" | "kind" | "version">, newest?: number | null) {
  if (row.status !== "deployed") return `state.${row.status}` as const;
  if (newest === undefined || row.kind === "delete") return "state.deployed";
  return row.version === newest ? "state.live" : "state.wasLive";
}

const REFUSALS = [
  "invalid_field",
  "forbidden_field",
  "invalid_body",
  "invalid_note",
  "invalid_page",
  "read_only_agent",
  "membership_required",
  "agent_not_allowed",
  "wrong_actor",
  "forbidden",
  "not_found",
  "already_decided",
  "invalid_source",
  "name_conflict",
  "retry_transaction",
  "review_required",
  "stale_version",
  "team_changed",
  "unreadable_version",
  "config_too_large",
  "history_key_unavailable",
  "access_unavailable",
  "membership_unavailable",
  "store_unavailable",
] as const;

const refusalBody = z.object({
  detail: z.object({ code: z.string(), message: z.string().optional(), field: z.string().optional() }),
});

const CODES_BY_STATUS: Partial<Record<number, "signed_out" | "forbidden" | "not_found">> = {
  401: "signed_out",
  403: "forbidden",
  404: "not_found",
};

type Answered = ReturnType<typeof readFailure>;
export type Failure = Omit<Answered, "code"> & { code: Answered["code"] | "not_loaded" | "restore_refused" };

/** Why a request did not work, and whether what is on screen can still be trusted. */
export function readFailure(error: unknown) {
  const answered = error instanceof ApiError ? error : undefined;
  const detail = refusalBody.safeParse(answered?.body).data?.detail;
  const lost = !answered || answered.status < 400 || answered.status >= 500;
  const code =
    REFUSALS.find((known) => known === detail?.code) ??
    CODES_BY_STATUS[answered?.status ?? 0] ??
    (lost ? ("unanswered" as const) : ("failed" as const));
  return {
    code,
    field: detail?.field,
    message: detail?.message ?? answered?.message,
    reloadFirst: ["stale_version", "already_decided", "store_unavailable", "unanswered"].includes(code),
  };
}

/** A failed read saved nothing, so it must not say that something may have been saved. */
export function loadFailure(error: unknown): Failure {
  const failure = readFailure(error);
  const lost = failure.code === "unanswered" || failure.code === "store_unavailable";
  return lost ? { ...failure, code: "not_loaded" } : failure;
}

// Every read about an agent sits under this key, so one refusal can make all of them stale.
const agentReads = ["agentChanges"] as const;
// "always": a paused read would count as done while offline and lift the block on stale data.
const readOptions = { retry: false, networkMode: "always" } as const;

export const changeListKey = [...agentReads, "list"] as const;

export function useChanges(filters: { status?: ChangeStatus; resourceId?: string }, enabled = true) {
  const { accessToken } = useAuthorized();
  const options = {
    enabled,
    queryKey: [...changeListKey, filters.status, filters.resourceId],
    initialPageParam: null as string | null,
    getNextPageParam: (page: ChangePage) => page.next_cursor,
    ...readOptions,
  };
  return useInfiniteQuery({
    ...options,
    queryFn: ({ pageParam, signal }) => {
      const query = { status: filters.status, resource_id: filters.resourceId, cursor: pageParam };
      return apiClient.get<ChangePage>("/v1/change_requests", { accessToken, query, signal });
    },
  });
}

export interface ChangeDetail extends ChangeSummary {
  note: string | null;
  config: Record<string, unknown> | null;
  diff: Record<string, unknown> | null;
  suggested_change: Record<string, unknown> | null;
  current_version: number | null;
  actions: ("deploy" | "reject" | "withdraw")[];
}

const changeKey = (id: string) => [...agentReads, "one", id] as const;

export function useChange(id: string) {
  const { accessToken } = useAuthorized();
  const options = { queryKey: changeKey(id), ...readOptions };
  return useQuery({
    ...options,
    queryFn: ({ signal }) =>
      apiClient.get<ChangeDetail>(`/v1/change_requests/${encodeURIComponent(id)}`, { accessToken, signal }),
  });
}

export type Action =
  | { type: "propose"; body: Proposal }
  | { type: "withdraw"; id: string }
  | { type: "decide"; id: string; deploy: boolean; note: string }
  | { type: "restore"; agentId: string; source: number; expected: number };

function submit(accessToken: string | null, action: Action) {
  if (action.type === "propose") {
    return apiClient.post<ChangeDetail>("/v1/change_requests", { accessToken, body: action.body });
  }
  if (action.type === "restore") {
    const path = `/v1/agents/${encodeURIComponent(action.agentId)}/rollback`;
    const body = { version: action.source, expected_version: action.expected };
    return apiClient.post<ChangeDetail>(path, { accessToken, body });
  }
  const path = `/v1/change_requests/${encodeURIComponent(action.id)}`;
  if (action.type === "withdraw") return apiClient.post<ChangeDetail>(`${path}/withdraw`, { accessToken, body: {} });
  const body = { deploy: action.deploy, ...(action.note.trim() && { note: action.note }) };
  return apiClient.post<ChangeDetail>(`${path}/decide`, { accessToken, body });
}

const changesAgent = (action: Action) => action.type === "restore" || (action.type === "decide" && action.deploy);

function actionFailure(error: unknown, action?: Action): Failure {
  const failure = readFailure(error);
  const restoreRefused = action?.type === "restore" && failure.code === "review_required";
  return restoreRefused ? { ...failure, code: "restore_refused" } : failure;
}

/** One write at a time. `onAgentChanged` also fires when an answer is lost, since the agent may have changed. */
export function useChangeAction(onAgentChanged?: () => void) {
  const { accessToken } = useAuthorized();
  const { t } = useTranslation("translation", { keyPrefix: "agents.changes" });
  const client = useQueryClient();
  const sending = useRef(false);
  const options = {
    retry: false,
    networkMode: "always" as const,
    mutationFn: (action: Action) => submit(accessToken, action),
    onSuccess: (detail: ChangeDetail, action: Action) => {
      client.setQueryData(changeKey(detail.id), detail);
      void client.invalidateQueries({ queryKey: changeListKey });
      const done = action.type === "restore" ? "done.restored" : "done.approved";
      toast.success(t(detail.status === "deployed" ? done : `state.${detail.status}`));
      if (changesAgent(action)) onAgentChanged?.();
    },
    onError: (error: unknown, action: Action) => {
      if (!readFailure(error).reloadFirst) return;
      // What is not on screen is dropped now; `reload` reads the rest again.
      client.removeQueries({ queryKey: agentReads, type: "inactive" });
      if (changesAgent(action)) onAgentChanged?.();
    },
    onSettled: () => {
      sending.current = false;
    },
  };
  const mutation = useMutation(options);
  function send(action: Action, onDone?: (detail: ChangeDetail) => void) {
    if (sending.current) return;
    sending.current = true;
    mutation.mutate(action, { onSuccess: onDone });
  }
  /** The failure and its block stay until everything on screen has been read again. */
  async function reload() {
    try {
      await client.refetchQueries({ queryKey: agentReads, type: "active" }, { throwOnError: true });
    } catch {
      return;
    }
    mutation.reset();
  }
  const failure = mutation.isError ? actionFailure(mutation.error, mutation.variables) : undefined;
  return {
    send,
    failure,
    busy: mutation.isPending,
    locked: mutation.isPending || mutation.isSuccess,
    reload,
    dismiss: mutation.reset,
  };
}

export function useProposalTeams(userId: string) {
  const { accessToken } = useAuthorized();
  const options = { queryKey: ["agentChangeTeams", userId], retry: false };
  return useQuery({ ...options, queryFn: (): Promise<Team[]> => teamListCall(accessToken ?? "", null, userId) });
}

const editableKey = [...agentReads, "targets"] as const;

/** The agents this member may propose to edit for `teamId`. Nothing is asked until a team is picked. */
export function useEditableAgents(teamId: string) {
  const { accessToken } = useAuthorized();
  const options = { queryKey: [...editableKey, teamId], enabled: teamId !== "", staleTime: 0, ...readOptions };
  return useQuery({
    ...options,
    queryFn: ({ signal }) => {
      const request = { accessToken, query: { team_id: teamId }, signal };
      return apiClient.get<EditableAgent[]>("/v1/change_requests/agents", request);
    },
  });
}

export type Viewer = { admin: boolean; userId: string };

type Users = { users?: { user_id: string; user_email: string | null }[] };

export function usePeople({ admin, userId }: Viewer, batches: readonly (string | null)[][]) {
  const { accessToken } = useAuthorized();
  const { t } = useTranslation("translation", { keyPrefix: "agents.changes" });
  const results = useQueries({
    queries: batches.map((batch) => {
      const ids = [...new Set(batch)]
        .filter((id) => id !== null)
        .sort()
        .join(",");
      return {
        queryKey: ["agentChangePeople", ids],
        enabled: admin && ids !== "",
        retry: false,
        queryFn: ({ signal }: { signal: AbortSignal }) =>
          apiClient.get<Users>("/user/list", { accessToken, query: { user_ids: ids, page_size: 100 }, signal }),
      };
    }),
  });
  // Matched by the whole ID, because the proxy searches a single one as part of an ID.
  const emails = new Map(results.flatMap((result) => result.data?.users ?? []).map((u) => [u.user_id, u.user_email]));
  const named = (id: string) => emails.get(id) || id;
  return {
    author: (id: string) => {
      if (admin) return named(id);
      return id === userId ? t("you") : id;
    },
    decision: (id: string) => {
      if (admin) return t("decisionBy", { actor: named(id) });
      return id === userId ? t("decidedByYou") : t("decidedByAdmin");
    },
  };
}
