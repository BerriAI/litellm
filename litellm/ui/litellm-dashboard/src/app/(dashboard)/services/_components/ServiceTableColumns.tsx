import type { ColumnDef } from "@tanstack/react-table";
import type { TFunction } from "i18next";
import { Eye, MoreHorizontal, Pencil, Trash2 } from "lucide-react";

import type { ManagedService, ServiceDefinition } from "@/app/(dashboard)/hooks/services/useServices";
import { DataTableSortHeader } from "@/components/shared/DataTable";
import { IdentityCell, StatusBadge } from "@/components/shared/table_cells";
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

import { sourceLabel, typeLabel } from "./serviceLabels";

const addressOf = (service: ServiceDefinition): string =>
  service.type === "http" ? service.url : `${service.host}/${service.database}`;

interface ServiceTableColumnsDeps {
  readonly onOpen: (service: ManagedService) => void;
  readonly onDelete: (service: ManagedService) => void;
  readonly t: TFunction;
}

export const getServiceTableColumns = ({
  onOpen,
  onDelete,
  t,
}: ServiceTableColumnsDeps): ColumnDef<ManagedService>[] => [
  {
    id: "name",
    accessorFn: ({ definition }) => definition.name,
    meta: { title: t("services.columns.service") },
    header: ({ column }) => <DataTableSortHeader column={column} title={t("services.columns.service")} />,
    size: 220,
    sortingFn: "alphanumeric",
    cell: ({ row }) => (
      <IdentityCell
        title={row.original.definition.name}
        badge={row.original.in_config_file && <Badge variant="outline">{t("services.inConfigFile")}</Badge>}
        onClick={() => onOpen(row.original)}
      />
    ),
  },
  {
    id: "type",
    accessorFn: ({ definition }) => definition.type,
    meta: { title: t("services.columns.type") },
    header: ({ column }) => <DataTableSortHeader column={column} title={t("services.columns.type")} />,
    size: 120,
    cell: ({ row }) => <Badge variant="secondary">{typeLabel(row.original.definition.type, t)}</Badge>,
  },
  {
    id: "address",
    accessorFn: ({ definition }) => addressOf(definition),
    meta: { title: t("services.columns.address") },
    header: t("services.columns.address"),
    size: 320,
    enableSorting: false,
    cell: ({ row }) => <span className="block truncate font-mono text-xs">{addressOf(row.original.definition)}</span>,
  },
  {
    id: "source",
    accessorFn: ({ definition }) => definition.source,
    meta: { title: t("services.columns.key") },
    header: t("services.columns.key"),
    size: 200,
    enableSorting: false,
    cell: ({ row }) => (
      <span className="text-sm text-muted-foreground">{sourceLabel(row.original.definition.source, t)}</span>
    ),
  },
  {
    id: "status",
    accessorFn: ({ definition }) => String(definition.enabled),
    meta: { title: t("services.columns.status") },
    header: ({ column }) => <DataTableSortHeader column={column} title={t("services.columns.status")} />,
    size: 100,
    cell: ({ row }) =>
      row.original.definition.enabled ? (
        <StatusBadge tone="success" label={t("services.on")} />
      ) : (
        <StatusBadge tone="neutral" label={t("services.off")} />
      ),
  },
  {
    id: "actions",
    meta: { className: "text-right", headerClassName: "text-right" },
    header: () => <span className="sr-only">{t("services.columns.actions")}</span>,
    size: 64,
    enableSorting: false,
    enableHiding: false,
    cell: ({ row }) => {
      const service = row.original;
      return (
        <DropdownMenu>
          <DropdownMenuTrigger
            aria-label={t("services.actions", { name: service.definition.name })}
            className={cn(buttonVariants({ variant: "ghost", size: "icon-sm" }), "text-muted-foreground")}
          >
            <MoreHorizontal className="size-4" />
          </DropdownMenuTrigger>
          <DropdownMenuContent align="end" className="w-40">
            {service.in_config_file ? (
              <DropdownMenuItem onClick={() => onOpen(service)}>
                <Eye />
                {t("services.view")}
              </DropdownMenuItem>
            ) : (
              <>
                <DropdownMenuItem onClick={() => onOpen(service)}>
                  <Pencil />
                  {t("services.edit")}
                </DropdownMenuItem>
                <DropdownMenuSeparator />
                <DropdownMenuItem variant="destructive" onClick={() => onDelete(service)}>
                  <Trash2 />
                  {t("services.delete")}
                </DropdownMenuItem>
              </>
            )}
          </DropdownMenuContent>
        </DropdownMenu>
      );
    },
  },
];
