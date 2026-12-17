import { backgroundFetchClient } from "./api";
import { ApiError } from "./client";

export type FactoryView = "app" | "sidebar";

export const isFactoryUnconfigured = (error: unknown): boolean => error instanceof ApiError && error.status === 404;

export const requestFactoryEntry = async (view: FactoryView, theme: "dark" | "light"): Promise<string> => {
  const { data } = await backgroundFetchClient.GET("/factory/ticket");
  if (!data) throw new ApiError("Factory ticket was empty", 502, null);
  await fetch(`${data.factory_url}/_f/health`, { mode: "no-cors" });
  const query = new URLSearchParams({ ticket: data.ticket, view, theme });
  return `${data.factory_url}/_f/enter?${query.toString()}`;
};
