import { useTranslation } from "react-i18next";
import { X } from "lucide-react";

import {
  useAssignRole,
  useRoles,
  useUnassignRole,
  useUserRoles,
  type AssignedRole,
} from "@/app/(dashboard)/hooks/roles/useRoles";
import { ErrorState } from "@/components/shared/ErrorState";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card } from "@/components/ui/card";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Skeleton } from "@/components/ui/skeleton";

interface AssignedRoleListProps {
  readonly roles: readonly AssignedRole[];
  readonly disabled: boolean;
  readonly onRemove: (roleId: string) => void;
}

const AssignedRoleList = ({ roles, disabled, onRemove }: AssignedRoleListProps) => {
  const { t } = useTranslation();
  if (roles.length === 0) return <p>{t("users.userInfo.roles.none")}</p>;
  return (
    <ul className="space-y-1">
      {roles.map(({ role_id, name, known }) => (
        <li key={role_id} className="flex items-center justify-between gap-2">
          <span className="flex flex-wrap items-center gap-2">
            {name ?? role_id}
            {!known && <Badge variant="outline">{t("users.userInfo.roles.unknown")}</Badge>}
          </span>
          <Button
            variant="ghost"
            size="icon-sm"
            disabled={disabled}
            aria-label={t("users.userInfo.roles.remove", { name: name ?? role_id })}
            onClick={() => onRemove(role_id)}
          >
            <X />
          </Button>
        </li>
      ))}
    </ul>
  );
};

export const UserRolesCard = ({ userId }: { userId: string }) => {
  const { t } = useTranslation();
  const assigned = useUserRoles(userId);
  const available = useRoles();
  const assign = useAssignRole();
  const unassign = useUnassignRole();
  const busy = assign.isPending || unassign.isPending;
  const held = new Set(assigned.data?.map(({ role_id }) => role_id));
  const choices = (available.data?.roles ?? []).filter(({ role_id }) => !held.has(role_id));

  return (
    <Card className="block p-6">
      <p>{t("users.userInfo.roles.title")}</p>
      <div className="mt-2 space-y-3">
        {assigned.isPending && <Skeleton className="h-8 w-full" />}
        {assigned.error && <ErrorState message={assigned.error.message} onRetry={() => void assigned.refetch()} />}
        {assigned.data && (
          <>
            <AssignedRoleList
              roles={assigned.data}
              disabled={busy}
              onRemove={(roleId) => unassign.mutate({ userId, roleId })}
            />
            {available.error && (
              <ErrorState message={available.error.message} onRetry={() => void available.refetch()} />
            )}
            <Select
              items={choices.map(({ role_id, name }) => ({ value: role_id, label: name }))}
              value={null}
              disabled={busy || choices.length === 0}
              onValueChange={(roleId: string | null) => {
                if (roleId !== null) assign.mutate({ userId, roleId });
              }}
            >
              <SelectTrigger className="w-full" aria-label={t("users.userInfo.roles.add")}>
                <SelectValue placeholder={t("users.userInfo.roles.add")} />
              </SelectTrigger>
              <SelectContent>
                {choices.map(({ role_id, name, description }) => (
                  <SelectItem key={role_id} value={role_id}>
                    <span className="flex flex-col">
                      {name}
                      <span className="text-xs text-muted-foreground">{description}</span>
                    </span>
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          </>
        )}
      </div>
    </Card>
  );
};
