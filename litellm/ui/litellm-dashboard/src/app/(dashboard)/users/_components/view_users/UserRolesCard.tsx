import { useId } from "react";
import { useTranslation } from "react-i18next";
import { Plus, Trash2 } from "lucide-react";

import { useAssignRole, useRoles, useUnassignRole, useUserRoles } from "@/app/(dashboard)/hooks/roles/useRoles";
import useAuthorized from "@/app/(dashboard)/hooks/useAuthorized";
import BetaBadge from "@/components/BetaBadge";
import { ErrorState } from "@/components/shared/ErrorState";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card } from "@/components/ui/card";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { Skeleton } from "@/components/ui/skeleton";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import type { AssignedRole } from "@/app/(dashboard)/hooks/roles/types";

interface AssignedRoleTableProps {
  readonly roles: readonly AssignedRole[];
  readonly disabled: boolean;
  readonly onRemove: (roleId: string) => void;
}

const AssignedRoleTable = ({ roles, disabled, onRemove }: AssignedRoleTableProps) => {
  const { t } = useTranslation();
  if (roles.length === 0) return <p>{t("users.userInfo.roles.none")}</p>;
  return (
    <div className="max-h-60 overflow-y-auto">
      <Table>
        <TableHeader>
          <TableRow>
            <TableHead>{t("users.userInfo.roles.name")}</TableHead>
            <TableHead className="text-right">{t("users.userInfo.overview.actions")}</TableHead>
          </TableRow>
        </TableHeader>
        <TableBody>
          {roles.map(({ role_id, name, known }) => (
            <TableRow key={role_id}>
              <TableCell className="whitespace-normal">
                <span className="flex flex-wrap items-center gap-2 wrap-anywhere">
                  {name ?? role_id}
                  {!known && <Badge variant="outline">{t("users.userInfo.roles.unknown")}</Badge>}
                </span>
              </TableCell>
              <TableCell className="text-right">
                <Button
                  variant="ghost"
                  size="icon-sm"
                  className="text-destructive"
                  disabled={disabled}
                  aria-label={t("users.userInfo.roles.remove", { name: name ?? role_id })}
                  onClick={() => onRemove(role_id)}
                >
                  <Trash2 />
                </Button>
              </TableCell>
            </TableRow>
          ))}
        </TableBody>
      </Table>
    </div>
  );
};

export const UserRolesCard = ({ userId }: { userId: string }) => {
  const { t } = useTranslation();
  const licenseNoteId = useId();
  const licensed = useAuthorized().premiumUser === true;
  const assigned = useUserRoles(userId);
  const available = useRoles();
  const assign = useAssignRole();
  const unassign = useUnassignRole();
  const busy = assign.isPending || unassign.isPending;
  const held = new Set(assigned.data?.map(({ role_id }) => role_id));
  const offered = assigned.data === undefined ? [] : available.data?.roles ?? [];
  const choices = offered.filter(({ role_id }) => !held.has(role_id));
  const noneExist = available.data?.roles.length === 0 && assigned.data?.length === 0;
  // Lost access fails both reads with the same words, so the card says it once and retries both.
  const failure = assigned.error ?? available.error;
  const retry = () => {
    void assigned.refetch();
    void available.refetch();
  };

  return (
    <Card className="block p-6">
      <div className="mb-2 flex items-center justify-between">
        <p>
          <BetaBadge>{t("users.userInfo.roles.title")}</BetaBadge>
        </p>
        <DropdownMenu>
          <DropdownMenuTrigger
            disabled={!licensed || busy || choices.length === 0}
            aria-describedby={licensed ? undefined : licenseNoteId}
            render={<Button variant="ghost" size="sm" />}
          >
            <Plus />
            {t("users.userInfo.roles.add")}
          </DropdownMenuTrigger>
          <DropdownMenuContent align="end" className="w-64">
            {choices.map(({ role_id, name, description }) => (
              <DropdownMenuItem key={role_id} onClick={() => assign.mutate({ userId, roleId: role_id })}>
                <span className="flex min-w-0 flex-col whitespace-normal break-words">
                  {name}
                  <span className="text-xs text-muted-foreground">{description}</span>
                </span>
              </DropdownMenuItem>
            ))}
          </DropdownMenuContent>
        </DropdownMenu>
      </div>
      {!licensed && (
        <p id={licenseNoteId} className="text-xs text-muted-foreground">
          {t("users.userInfo.roles.licenseNeeded")}
        </p>
      )}
      <div className="mt-2 space-y-3">
        {assigned.isPending && <Skeleton className="h-8 w-full" role="status" aria-label={t("users.roles.loading")} />}
        {failure && <ErrorState message={failure.message} onRetry={retry} />}
        {noneExist && <p className="text-sm text-muted-foreground">{t("users.userInfo.roles.noneToGive")}</p>}
        {!noneExist && assigned.data && (
          <AssignedRoleTable
            roles={assigned.data}
            disabled={busy}
            onRemove={(roleId) => unassign.mutate({ userId, roleId })}
          />
        )}
      </div>
    </Card>
  );
};
