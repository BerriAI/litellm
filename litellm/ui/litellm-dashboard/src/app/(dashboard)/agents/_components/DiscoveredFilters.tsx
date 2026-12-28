import type { Table } from "@tanstack/react-table";
import type { TFunction } from "i18next";
import { useTranslation } from "react-i18next";

import { DataTableFilterDrawer, DataTableFilterField } from "@/components/shared/DataTable";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";

import type { AgentRow } from "./DiscoveredTableColumns";
import { CLOUDS } from "./discoveryRows";
import type { Source } from "./discoveryTypes";

export const FILTERS = ["status", "cloud", "account"] as const;
export type Filter = (typeof FILTERS)[number];

const ALL = "all";

/** What each filter is called, and its choices by value. */
export function filterChoices(sources: readonly Source[], t: TFunction) {
  const providers = Object.entries(CLOUDS).filter(([provider]) => sources.some((s) => s.provider === provider));
  return {
    status: {
      label: t("agents.discovery.filters.status"),
      options: {
        unmatched: t("agents.discovery.notAdded"),
        matched: t("agents.discovery.filters.added"),
        removed: t("agents.discovery.filters.removed"),
      },
    },
    cloud: {
      label: t("agents.discovery.filters.cloud"),
      options: Object.fromEntries(providers.map(([provider, cloud]) => [provider, cloud.name])),
    },
    account: {
      label: t("agents.discovery.columns.account"),
      options: Object.fromEntries(sources.map((s) => [s.source_id, s.name])),
    },
  } satisfies Record<Filter, { label: string; options: Record<string, string> }>;
}

/** The name of a filter's value, such as an account's name for its id. */
export function filterName(choices: ReturnType<typeof filterChoices>, id: string, value: unknown): string {
  const options: Record<string, string> = FILTERS.flatMap((f) => (f === id ? [choices[f].options] : []))[0] ?? {};
  return options[String(value)] ?? String(value);
}

interface Props {
  table: Table<AgentRow>;
  choices: ReturnType<typeof filterChoices>;
  open: boolean;
  onOpenChange: (open: boolean) => void;
}

export function DiscoveredFilters({ table, choices, open, onOpenChange }: Props) {
  const { t } = useTranslation();
  return (
    <DataTableFilterDrawer table={table} open={open} onOpenChange={onOpenChange}>
      {({ get, set }) =>
        FILTERS.map((id) => {
          const { label } = choices[id];
          const items = { [ALL]: t("agents.discovery.filters.all"), ...choices[id].options };
          return (
            <DataTableFilterField key={id} label={label}>
              <Select
                items={items}
                value={String(get(id) ?? ALL)}
                onValueChange={(value) => set(id, value === ALL ? undefined : value)}
              >
                <SelectTrigger className="w-full" aria-label={label}>
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  {Object.entries(items).map(([value, name]) => (
                    <SelectItem key={value} value={value}>
                      {name}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            </DataTableFilterField>
          );
        })
      }
    </DataTableFilterDrawer>
  );
}
