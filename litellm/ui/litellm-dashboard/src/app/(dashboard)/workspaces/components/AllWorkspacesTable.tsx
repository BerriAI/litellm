"use client";

import { useTranslation } from "react-i18next";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import {
  NUMERIC_CELL_CLASS,
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";
import type { AdminWorkspace } from "@/lib/http/workspacesService";
import { formatUsd } from "../utils";

type Action = "stop" | "release" | "delete";

interface AllWorkspacesTableProps {
  workspaces: readonly AdminWorkspace[];
  busy: boolean;
  onAction: (id: string, action: Action) => void;
}

const STATE_LABELS = {
  running: "workspaces.state.running",
  stopped: "workspaces.state.stopped",
  user_removed: "workspaces.state.userRemoved",
} as const;

const STATE_VARIANTS = {
  running: "default",
  stopped: "secondary",
  user_removed: "destructive",
} as const;

export function AllWorkspacesTable({ workspaces, busy, onAction }: AllWorkspacesTableProps) {
  const { t, i18n } = useTranslation();
  if (workspaces.length === 0)
    return <p className="p-6 text-sm text-muted-foreground">{t("workspaces.admin.empty")}</p>;
  return (
    <Table>
      <TableHeader>
        <TableRow>
          <TableHead>{t("workspaces.admin.developer")}</TableHead>
          <TableHead>{t("workspaces.panel.team")}</TableHead>
          <TableHead>{t("workspaces.admin.state")}</TableHead>
          <TableHead className={NUMERIC_CELL_CLASS}>{t("workspaces.admin.sessions")}</TableHead>
          <TableHead className={NUMERIC_CELL_CLASS}>{t("workspaces.admin.spend")}</TableHead>
          <TableHead>{t("workspaces.admin.actions")}</TableHead>
        </TableRow>
      </TableHeader>
      <TableBody>
        {workspaces.map((workspace) => {
          const developer = workspace.email || workspace.user_id;
          return (
            <TableRow key={workspace.id}>
              <TableCell className="font-medium">{developer}</TableCell>
              <TableCell>{workspace.team_alias ?? ""}</TableCell>
              <TableCell>
                <div className="flex flex-col gap-1">
                  <Badge className="self-start" variant={STATE_VARIANTS[workspace.state]}>
                    {t(STATE_LABELS[workspace.state])}
                  </Badge>
                  {workspace.state === "user_removed" && (
                    <span className="text-xs text-muted-foreground">{t("workspaces.admin.retained")}</span>
                  )}
                </div>
              </TableCell>
              <TableCell className={NUMERIC_CELL_CLASS}>{workspace.sessions ?? ""}</TableCell>
              <TableCell className={NUMERIC_CELL_CLASS}>
                {formatUsd(workspace.usage?.spend, i18n.language) ?? ""}
              </TableCell>
              <TableCell>
                <div className="flex gap-1">
                  {workspace.state === "running" && (
                    <Button
                      variant="outline"
                      size="sm"
                      disabled={busy}
                      aria-label={t("workspaces.admin.stopFor", { developer })}
                      onClick={() => onAction(workspace.id, "stop")}
                    >
                      {t("workspaces.panel.stop")}
                    </Button>
                  )}
                  {workspace.state === "user_removed" && (
                    <Button
                      variant="outline"
                      size="sm"
                      disabled={busy}
                      aria-label={t("workspaces.admin.releaseFor", { developer })}
                      onClick={() => onAction(workspace.id, "release")}
                    >
                      {t("workspaces.admin.release")}
                    </Button>
                  )}
                  <Button
                    variant="ghost"
                    size="sm"
                    disabled={busy}
                    aria-label={t("workspaces.admin.deleteFor", { developer })}
                    onClick={() => {
                      if (window.confirm(t("workspaces.admin.deleteConfirm", { developer }))) {
                        onAction(workspace.id, "delete");
                      }
                    }}
                  >
                    {t("workspaces.admin.delete")}
                  </Button>
                </div>
              </TableCell>
            </TableRow>
          );
        })}
      </TableBody>
    </Table>
  );
}
