import { useState } from "react";
import { useQueryClient } from "@tanstack/react-query";
import { useTranslation } from "react-i18next";
import { mcpServersKeys } from "@/app/(dashboard)/hooks/mcpServers/useMCPServers";
import {
  AlertDialog,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
} from "@/components/ui/alert-dialog";
import { Button } from "@/components/ui/button";
import { Card } from "@/components/ui/card";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { $api } from "@/lib/http/api";

const versionsPath = "/v1/mcp/server/{server_id}/versions";

export function MCPServerVersionHistory({ serverId }: { serverId: string }) {
  const { t, i18n } = useTranslation();
  const queryClient = useQueryClient();
  const [selectedVersion, setSelectedVersion] = useState<number | null>(null);
  const [rollbackVersion, setRollbackVersion] = useState<number | null>(null);
  const [rolledBack, setRolledBack] = useState(false);
  const listParams = { params: { path: { server_id: serverId } } };
  const history = $api.useInfiniteQuery("get", versionsPath, listParams, {
    pageParamName: "before_version",
    initialPageParam: null,
    getNextPageParam: (page) => {
      const oldest = page.at(-1)?.version;
      return page.length === 100 && oldest !== undefined && oldest > 1 ? oldest : undefined;
    },
  });
  const versions = history.data?.pages.flat() ?? [];
  const detail = $api.useQuery(
    "get",
    "/v1/mcp/server/{server_id}/versions/{version}",
    { params: { path: { server_id: serverId, version: selectedVersion ?? 1 } } },
    { enabled: selectedVersion !== null },
  );
  const rollback = $api.useMutation("post", "/v1/mcp/server/{server_id}/versions/{version}/rollback", {
    onSuccess: async () => {
      setRollbackVersion(null);
      setRolledBack(true);
      await Promise.all([
        queryClient.invalidateQueries({ queryKey: $api.queryOptions("get", versionsPath, listParams).queryKey }),
        queryClient.invalidateQueries({ queryKey: mcpServersKeys.all }),
        queryClient.invalidateQueries({ queryKey: ["mcpTools", serverId] }),
      ]);
    },
  });

  function openRollback(version: number) {
    setRolledBack(false);
    rollback.reset();
    setRollbackVersion(version);
  }

  return (
    <Card className="gap-4 p-6">
      <div>
        <h2 className="font-semibold">{t("mcpServers.serverView.versions.title")}</h2>
        <p className="text-sm text-muted-foreground">{t("mcpServers.serverView.versions.scope")}</p>
      </div>
      {rolledBack && <p role="status">{t("mcpServers.serverView.versions.restored")}</p>}
      {history.isPending && <p>{t("mcpServers.serverView.versions.loading")}</p>}
      {history.isError && <p role="alert">{t("mcpServers.serverView.versions.historyError")}</p>}
      {history.isSuccess && versions.length === 0 && <p>{t("mcpServers.serverView.versions.empty")}</p>}
      {versions.length > 0 && (
        <Table>
          <TableHeader>
            <TableRow>
              <TableHead>{t("mcpServers.serverView.versions.version")}</TableHead>
              <TableHead>{t("mcpServers.serverView.versions.change")}</TableHead>
              <TableHead>{t("mcpServers.serverView.versions.actor")}</TableHead>
              <TableHead>{t("mcpServers.serverView.versions.time")}</TableHead>
              <TableHead>{t("mcpServers.serverView.versions.actions")}</TableHead>
            </TableRow>
          </TableHeader>
          <TableBody>
            {versions.map((entry) => (
              <TableRow key={entry.version}>
                <TableCell>{entry.version}</TableCell>
                <TableCell>{t(`mcpServers.serverView.versions.types.${entry.change_type}`)}</TableCell>
                <TableCell>{entry.created_by}</TableCell>
                <TableCell>{new Date(entry.created_at).toLocaleString(i18n.language)}</TableCell>
                <TableCell className="flex gap-2">
                  <Button
                    variant="ghost"
                    size="sm"
                    aria-expanded={selectedVersion === entry.version}
                    onClick={() => setSelectedVersion(selectedVersion === entry.version ? null : entry.version)}
                  >
                    {t("mcpServers.serverView.versions.view")}
                  </Button>
                  {entry.change_type !== "delete" && (
                    <Button variant="outline" size="sm" onClick={() => openRollback(entry.version)}>
                      {t("mcpServers.serverView.versions.rollback")}
                    </Button>
                  )}
                </TableCell>
              </TableRow>
            ))}
          </TableBody>
        </Table>
      )}
      {history.hasNextPage && (
        <Button variant="outline" disabled={history.isFetching} onClick={() => void history.fetchNextPage()}>
          {t("mcpServers.serverView.versions.loadOlder")}
        </Button>
      )}
      {selectedVersion !== null && (
        <section>
          <h3 className="mb-2 font-medium">
            {t("mcpServers.serverView.versions.details", { version: selectedVersion })}
          </h3>
          {detail.isPending && <p>{t("mcpServers.serverView.versions.loading")}</p>}
          {detail.isError && <p role="alert">{t("mcpServers.serverView.versions.detailError")}</p>}
          {detail.data && (
            <pre className="overflow-auto rounded-md bg-muted p-4 text-sm">
              {JSON.stringify(detail.data.snapshot, null, 2)}
            </pre>
          )}
        </section>
      )}
      <AlertDialog
        open={rollbackVersion !== null}
        onOpenChange={(open) => {
          if (!open && !rollback.isPending) setRollbackVersion(null);
        }}
      >
        <AlertDialogContent>
          <AlertDialogHeader>
            <AlertDialogTitle>
              {t("mcpServers.serverView.versions.confirmTitle", { version: rollbackVersion })}
            </AlertDialogTitle>
            <AlertDialogDescription>{t("mcpServers.serverView.versions.confirmDescription")}</AlertDialogDescription>
          </AlertDialogHeader>
          {rollback.isError && <p role="alert">{t("mcpServers.serverView.versions.rollbackError")}</p>}
          <AlertDialogFooter>
            <AlertDialogCancel disabled={rollback.isPending}>
              {t("mcpServers.serverView.versions.cancel")}
            </AlertDialogCancel>
            <Button
              disabled={rollback.isPending}
              onClick={() => {
                if (rollbackVersion !== null) {
                  rollback.mutate({ params: { path: { server_id: serverId, version: rollbackVersion } } });
                }
              }}
            >
              {t("mcpServers.serverView.versions.confirm")}
            </Button>
          </AlertDialogFooter>
        </AlertDialogContent>
      </AlertDialog>
    </Card>
  );
}
