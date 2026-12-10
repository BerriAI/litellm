"use client";

import { useQuery } from "@tanstack/react-query";
import { useTranslation } from "react-i18next";
import { Button } from "@/components/ui/button";
import type { WorkspacesService } from "@/lib/http/workspacesService";

export function WorkspaceFrame({ service }: { service: WorkspacesService }) {
  const { t } = useTranslation();
  const entryQuery = {
    queryKey: ["workspaces", "enter"],
    queryFn: () => service.enterUrl(),
    staleTime: Infinity,
    gcTime: 0,
    retry: false,
    refetchOnWindowFocus: false,
    refetchOnReconnect: false,
  } as const;
  const entry = useQuery(entryQuery);
  if (entry.isError)
    return (
      <div className="flex flex-1 flex-col items-center justify-center gap-3 p-8 text-sm">
        <p role="alert">{t("workspaces.frame.signInFailed")}</p>
        <Button variant="outline" onClick={() => entry.refetch()}>
          {t("workspaces.retry")}
        </Button>
      </div>
    );
  if (!entry.data)
    return (
      <p role="status" className="p-8 text-sm text-muted-foreground">
        {t("workspaces.frame.opening")}
      </p>
    );
  return (
    <iframe
      src={entry.data}
      title={t("workspaces.frame.title")}
      className="min-h-0 w-full flex-1 border-0"
      allow="clipboard-read; clipboard-write"
      referrerPolicy="no-referrer"
    />
  );
}
