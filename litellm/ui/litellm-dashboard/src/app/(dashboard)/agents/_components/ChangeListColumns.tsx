import type { ColumnDef } from "@tanstack/react-table";
import type { TFunction } from "i18next";
import { useEffect, useRef } from "react";
import { DateCell, formatCellDate, IdentityCell } from "@/components/shared/table_cells";
import { StateBadge } from "./ChangeFeedback";
import type { stateKey } from "./changeRequests";

export type ChangeRow = {
  id: string;
  title: string;
  subtitle?: string;
  state: ReturnType<typeof stateKey>;
  author: string;
  createdAt: string;
  focused: boolean;
  open: () => void;
};

const WIDE_ONLY = { className: "hidden sm:table-cell" };

export function getChangeColumns(t: TFunction<"translation", "agents.changes">): ColumnDef<ChangeRow>[] {
  return [
    {
      accessorKey: "title",
      header: t("columns.change"),
      meta: { className: "w-full" },
      cell: ({ row }) => (
        <IdentityCell
          className="min-h-12 w-44 sm:w-64"
          titleClassName="line-clamp-2 whitespace-normal wrap-anywhere"
          title={<RowTitle title={row.original.title} focused={row.original.focused} />}
          subtitle={
            <span className="flex flex-col wrap-anywhere whitespace-normal">
              {row.original.subtitle}
              <span className="font-sans md:hidden">{row.original.author}</span>
              <span className="font-sans sm:hidden">{formatCellDate(new Date(row.original.createdAt), "date")}</span>
            </span>
          }
          onClick={row.original.open}
        />
      ),
    },
    {
      id: "state",
      header: t("columns.state"),
      cell: ({ row }) => <StateBadge state={row.original.state} />,
    },
    {
      accessorKey: "author",
      header: t("columns.by"),
      // The dialog only has room for this column at its full width, and a long email or ID wraps inside it.
      meta: { className: "hidden md:table-cell" },
      cell: ({ row }) => (
        <span className="block w-max max-w-44 whitespace-normal wrap-anywhere">{row.original.author}</span>
      ),
    },
    {
      accessorKey: "createdAt",
      header: t("columns.date"),
      meta: WIDE_ONLY,
      cell: ({ row }) => <DateCell value={row.original.createdAt} precision="date" />,
    },
  ];
}

function RowTitle({ title, focused }: { title: string; focused: boolean }) {
  const ref = useRef<HTMLSpanElement>(null);
  useEffect(() => {
    if (focused) ref.current?.closest("button")?.focus();
  }, [focused]);
  return (
    <span ref={ref} title={title}>
      {title}
    </span>
  );
}
