"use client";

import { Menu } from "@base-ui/react/menu";
import type { Table } from "@tanstack/react-table";
import { Check, Columns3 } from "lucide-react";

import { Button } from "@/components/ui/button";
import i18n from "@/i18n/i18n";
import { cn } from "@/lib/cva.config";

interface DataTableViewOptionsProps<TData> {
  table: Table<TData>;
  label?: string;
  iconOnly?: boolean;
  className?: string;
}

export function DataTableViewOptions<TData>({
  table,
  label = i18n.t("shared.dataTable.viewOptions.view"),
  iconOnly = false,
  className,
}: DataTableViewOptionsProps<TData>) {
  const hideableColumns = table.getAllLeafColumns().filter((column) => column.getCanHide());

  if (hideableColumns.length === 0) {
    return null;
  }

  return (
    <Menu.Root>
      <Menu.Trigger
        render={
          iconOnly ? (
            <Button
              variant="ghost"
              size="icon-xs"
              aria-label={label}
              title={label}
              className={cn(
                "text-muted-foreground/60 hover:text-foreground aria-expanded:bg-muted aria-expanded:text-foreground",
                className,
              )}
              data-testid="view-options-trigger"
            >
              <Columns3 />
            </Button>
          ) : (
            <Button variant="outline" size="sm" className={className} data-testid="view-options-trigger">
              <Columns3 />
              {label}
            </Button>
          )
        }
      />
      <Menu.Portal>
        <Menu.Positioner side="bottom" align="end" sideOffset={4} className="isolate z-popup">
          <Menu.Popup className="min-w-[12rem] rounded-md bg-popover p-1 text-sm text-popover-foreground shadow-md ring-1 ring-foreground/10 outline-hidden">
            {hideableColumns.map((column) => (
              <Menu.CheckboxItem
                key={column.id}
                checked={column.getIsVisible()}
                onCheckedChange={(checked) => column.toggleVisibility(checked)}
                closeOnClick={false}
                data-testid={`view-option-${column.id}`}
                className="relative flex cursor-default items-center gap-2 rounded-sm py-1.5 pe-2 ps-7 capitalize outline-hidden select-none data-highlighted:bg-accent data-highlighted:text-accent-foreground"
              >
                <Menu.CheckboxItemIndicator className="absolute start-2 flex size-4 items-center justify-center">
                  <Check className="size-3.5" />
                </Menu.CheckboxItemIndicator>
                {column.columnDef.meta?.title ??
                  (typeof column.columnDef.header === "string" ? column.columnDef.header : column.id)}
              </Menu.CheckboxItem>
            ))}
          </Menu.Popup>
        </Menu.Positioner>
      </Menu.Portal>
    </Menu.Root>
  );
}
