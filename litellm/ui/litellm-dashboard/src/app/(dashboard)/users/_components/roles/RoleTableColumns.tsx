import type { ColumnDef } from "@tanstack/react-table";
import type { TFunction } from "i18next";
import { Fragment } from "react";
import { Eye, MoreHorizontal, Pencil, Trash2 } from "lucide-react";

import { DataTableSortHeader } from "@/components/shared/DataTable";
import { IdentityCell } from "@/components/shared/table_cells";
import { Badge } from "@/components/ui/badge";
import { buttonVariants } from "@/components/ui/button";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { cn } from "@/lib/cva.config";
import type { CustomRole, Role } from "@/app/(dashboard)/hooks/roles/types";

import { roleAreas } from "./permissionAreas";

interface RoleTableColumnsDeps {
  readonly onView: (role: Role) => void;
  readonly onEdit: (role: CustomRole) => void;
  readonly onDelete: (role: CustomRole) => void;
  readonly t: TFunction;
}

export const getRoleTableColumns = ({ onView, onEdit, onDelete, t }: RoleTableColumnsDeps): ColumnDef<Role>[] => [
  {
    id: "name",
    accessorKey: "name",
    meta: { title: t("users.roles.columns.role") },
    header: ({ column }) => <DataTableSortHeader column={column} title={t("users.roles.columns.role")} />,
    size: 260,
    sortingFn: "alphanumeric",
    cell: ({ row }) => (
      <IdentityCell
        title={row.original.name}
        badge={<span className="truncate text-xs text-muted-foreground">{row.original.description}</span>}
        className="max-w-96"
        onClick={() => onView(row.original)}
      />
    ),
  },
  {
    id: "type",
    accessorFn: (role) => String(role.built_in),
    meta: { title: t("users.roles.columns.type") },
    header: ({ column }) => <DataTableSortHeader column={column} title={t("users.roles.columns.type")} />,
    size: 100,
    cell: ({ row }) => (
      <Badge variant={row.original.built_in ? "secondary" : "outline"}>
        {t(row.original.built_in ? "users.roles.builtIn" : "users.roles.custom")}
      </Badge>
    ),
  },
  {
    id: "permissions",
    meta: { title: t("users.roles.columns.permissions") },
    header: t("users.roles.columns.permissions"),
    size: 560,
    enableSorting: false,
    cell: ({ row }) => (
      <span className="block min-w-64 whitespace-normal text-sm text-muted-foreground">
        {roleAreas(row.original).map(({ area, items }, index) => (
          <Fragment key={area}>
            {index > 0 && ", "}
            <span className="whitespace-nowrap">{`${t(`users.roles.areas.${area}`)} (${items.length})`}</span>
          </Fragment>
        ))}
      </span>
    ),
  },
  {
    id: "actions",
    meta: { className: "text-right", headerClassName: "text-right" },
    header: () => <span className="sr-only">{t("users.roles.columns.actions")}</span>,
    size: 64,
    enableSorting: false,
    enableHiding: false,
    cell: ({ row }) => {
      const role = row.original;
      return (
        <DropdownMenu>
          <DropdownMenuTrigger
            aria-label={t("users.roles.actions", { name: role.name })}
            className={cn(buttonVariants({ variant: "ghost", size: "icon-sm" }), "text-muted-foreground")}
          >
            <MoreHorizontal className="size-4" />
          </DropdownMenuTrigger>
          <DropdownMenuContent align="end" className="w-40">
            <DropdownMenuItem onClick={() => onView(role)}>
              <Eye />
              {t("users.roles.view")}
            </DropdownMenuItem>
            {!role.built_in && (
              <>
                <DropdownMenuItem onClick={() => onEdit(role)}>
                  <Pencil />
                  {t("users.roles.edit")}
                </DropdownMenuItem>
                <DropdownMenuSeparator />
                <DropdownMenuItem variant="destructive" onClick={() => onDelete(role)}>
                  <Trash2 />
                  {t("users.roles.delete")}
                </DropdownMenuItem>
              </>
            )}
          </DropdownMenuContent>
        </DropdownMenu>
      );
    },
  },
];
