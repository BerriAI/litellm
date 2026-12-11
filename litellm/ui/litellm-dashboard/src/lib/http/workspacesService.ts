import { backgroundFetchClient } from "./api";
import { ApiError } from "./client";

export type WorkspacesView = "app" | "sidebar";

export const isWorkspacesUnconfigured = (error: unknown): boolean => error instanceof ApiError && error.status === 404;

export const requestWorkspacesEntry = async (view: WorkspacesView, theme: "dark" | "light"): Promise<string> => {
  const { data } = await backgroundFetchClient.GET("/workspaces/ticket");
  if (!data) throw new ApiError("Workspaces ticket was empty", 502, null);
  await fetch(`${data.workspaces_url}/_ws/health`, { mode: "no-cors" });
  const query = new URLSearchParams({ ticket: data.ticket, view, theme });
  return `${data.workspaces_url}/_ws/enter?${query.toString()}`;
};
