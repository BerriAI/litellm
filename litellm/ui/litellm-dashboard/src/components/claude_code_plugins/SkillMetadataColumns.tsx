import { DataTableSortHeader } from "@/components/shared/DataTable/DataTableSortHeader";
import type { ColumnDef } from "@tanstack/react-table";
import { DateCell, StatusBadge } from "@/components/shared/table_cells";
import { Badge } from "@/components/ui/badge";
import i18n from "@/i18n/i18n";
import type { SkillCatalogMetadata } from "./skillCatalog";
import { userIdentityLabel, type UserIdentityLookup } from "@/app/(dashboard)/hooks/users/useUsers";

const VISIBLE_TAGS = 2;

function TagsCell({ tags }: { tags: string[] }) {
  if (!tags.length) return <span>—</span>;
  const hidden = tags.length - VISIBLE_TAGS;
  return (
    <div className="flex max-w-52 items-center gap-1 overflow-hidden" title={tags.join(", ")}>
      {tags.slice(0, VISIBLE_TAGS).map((tag) => (
        <Badge key={tag} variant="secondary" className="max-w-28">
          <span className="truncate">{tag}</span>
        </Badge>
      ))}
      {hidden > 0 && (
        <Badge variant="outline" className="text-muted-foreground">
          +{hidden}
        </Badge>
      )}
    </div>
  );
}

const IDENTITY_LABELS = {
  created_by: "skills.table.columns.createdBy",
  approved_by: "skills.table.columns.approvedBy",
} as const;

export function getSkillMetadataColumns<T extends SkillCatalogMetadata>(
  users: UserIdentityLookup = {},
): ColumnDef<T>[] {
  return [
    {
      id: "download_count",
      accessorKey: "download_count",
      header: ({ column }) => <DataTableSortHeader column={column} title={i18n.t("skills.table.columns.downloads")} />,
      size: 120,
      sortUndefined: "last",
      accessorFn: (skill) => skill.download_count ?? undefined,
      cell: ({ row }) => (
        <span className="tabular-nums">{row.original.download_count?.toLocaleString(i18n.language) ?? "—"}</span>
      ),
    },
    {
      id: "keywords",
      header: i18n.t("skills.table.columns.tags"),
      size: 180,
      enableSorting: false,
      cell: ({ row }) => <TagsCell tags={row.original.keywords ?? []} />,
    },
    ...(["created_by", "approved_by"] as const).map(
      (field): ColumnDef<T> => ({
        id: field,
        accessorKey: field,
        size: 190,
        enableSorting: true,
        header: ({ column }) => (
          <DataTableSortHeader
            column={column}
            title={<span title={i18n.t("skills.table.identitySortHelp")}>{i18n.t(IDENTITY_LABELS[field])}</span>}
          />
        ),
        cell: ({ row }) => (
          <span className="block max-w-48 truncate text-xs" title={row.original[field] ?? undefined}>
            {userIdentityLabel(row.original[field], users) || i18n.t("skills.table.notRecorded")}
          </span>
        ),
      }),
    ),
    ...(["created_at", "updated_at"] as const).map(
      (field): ColumnDef<T> => ({
        id: field,
        accessorKey: field,
        size: 140,
        enableSorting: true,
        accessorFn: (skill) => (skill[field] ? new Date(skill[field]!).getTime() : undefined),
        sortUndefined: "last",
        header: ({ column }) => (
          <DataTableSortHeader
            column={column}
            title={i18n.t(field === "created_at" ? "skills.table.columns.createdAt" : "skills.table.columns.updatedAt")}
          />
        ),
        cell: ({ row }) => <DateCell value={row.original[field]} precision="date" />,
      }),
    ),
    {
      id: "security_scan_passed",
      accessorKey: "security_scan_passed",
      size: 130,
      enableSorting: true,
      header: ({ column }) => (
        <DataTableSortHeader
          column={column}
          title={<span title={i18n.t("skills.table.scanHelp")}>{i18n.t("skills.table.columns.securityScan")}</span>}
        />
      ),
      cell: ({ row }) => (
        <span title={i18n.t("skills.table.scanHelp")}>
          <StatusBadge
            tone="neutral"
            label={i18n.t(row.original.security_scan_passed ? "skills.table.publicYes" : "skills.table.publicNo")}
          />
        </span>
      ),
    },
  ];
}
