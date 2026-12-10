import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useMemo } from "react";
import { createWorkspacesService, type WorkspaceMe, type WorkspacesService } from "@/lib/http/workspacesService";
import { workspacePhase } from "../utils";

const ME_KEY = ["workspaces", "me"] as const;
const LIST_KEY = ["workspaces", "all"] as const;
const STARTING_POLL_MS = 2_000;
const USAGE_POLL_MS = 30_000;

export const useWorkspacesService = (): WorkspacesService => useMemo(() => createWorkspacesService(), []);

const pollInterval = (me: WorkspaceMe | undefined): number | false => {
  if (!me) return false;
  return workspacePhase(me) === "starting" ? STARTING_POLL_MS : USAGE_POLL_MS;
};

export const useMyWorkspace = (service: WorkspacesService) => {
  const options = {
    queryKey: ME_KEY,
    queryFn: () => service.me(),
    retry: false,
    refetchInterval: (query: { state: { data: WorkspaceMe | undefined } }) => pollInterval(query.state.data),
  };
  return useQuery(options);
};

export const useAllWorkspaces = (service: WorkspacesService, enabled: boolean) => {
  const options = { queryKey: LIST_KEY, queryFn: () => service.list(), enabled, retry: false };
  return useQuery(options);
};

export const useWorkspaceActions = (service: WorkspacesService) => {
  const queryClient = useQueryClient();
  const refresh = () =>
    Promise.all([
      queryClient.invalidateQueries({ queryKey: ME_KEY }),
      queryClient.invalidateQueries({ queryKey: LIST_KEY }),
    ]);
  return {
    start: useMutation({ mutationFn: (teamId?: string) => service.start(teamId), onSuccess: refresh }),
    stop: useMutation({ mutationFn: () => service.stop(), onSuccess: refresh }),
    saveGitToken: useMutation({
      mutationFn: (input: { host: string; username?: string; token: string }) => service.saveGitToken(input),
      onSuccess: refresh,
    }),
    removeGitCredential: useMutation({
      mutationFn: (host: string) => service.removeGitCredential(host),
      onSuccess: refresh,
    }),
    deleteMachine: useMutation({ mutationFn: (name: string) => service.deleteMachine(name), onSuccess: refresh }),
    act: useMutation({
      mutationFn: (input: { id: string; action: "stop" | "release" | "delete" }) => service.act(input.id, input.action),
      onSuccess: refresh,
    }),
  };
};
