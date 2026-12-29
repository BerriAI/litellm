"use client";

import type { ColumnDef } from "@tanstack/react-table";
import { useTranslation } from "react-i18next";

import { Logo } from "@/components/molecules/logo/Logo";
import { DataTableSortHeader } from "@/components/shared/DataTable";
import { CellTooltip, formatFullTimestamp, StatusBadge } from "@/components/shared/table_cells";
import { Button } from "@/components/ui/button";
import i18n from "@/i18n/i18n";

import { isUnmatched, matchOf, type Match } from "./discoveryMatch";
import { CLOUDS, relativeTime, scopeOf } from "./discoveryRows";
import type { DiscoveredAgent, Source } from "./discoveryTypes";

export interface AgentRow {
  agent: DiscoveredAgent;
  source?: Source;
}

interface ColumnDeps {
  now: number;
  agentId: (name: string) => string | undefined;
  onOpenAgent: (agentId: string) => void;
  onAdd?: (row: Required<AgentRow>) => void;
}

const MATCH_ORDER: Record<Match, number> = { none: 0, possible: 0, unchecked: 1, matched: 2 };

function AgentNameCell({ agent, source }: AgentRow) {
  return (
    <div className="flex items-center gap-2">
      {source && (
        <Logo
          src={CLOUDS[source.provider].logo}
          label={CLOUDS[source.provider].name}
          className="size-4.5 shrink-0 object-contain"
        />
      )}
      <span
        className="block max-w-72 truncate text-sm font-medium text-foreground max-[1440px]:max-w-48"
        title={agent.name}
      >
        {agent.name}
      </span>
    </div>
  );
}

function MatchCell({ agent, agentId, onOpenAgent }: AgentRow & Pick<ColumnDeps, "agentId" | "onOpenAgent">) {
  const { t } = useTranslation();
  const match = matchOf(agent);
  const { agents } = agent.registration;
  const first = agents[0];
  if (match === "unchecked") return <StatusBadge tone="neutral" label={t("agents.discovery.unchecked")} />;
  if (isUnmatched(agent)) return <StatusBadge tone="warning" label={t("agents.discovery.notAdded")} />;
  if (!first) return null;

  const id = first.kind === "agent" ? agentId(first.name) : undefined;
  const names = agents
    .map(({ name, version }) => (version ? t("agents.discovery.versioned", { name, version }) : name))
    .join(t("agents.discovery.listSeparator"));
  const name = id ? (
    <Button
      variant="link"
      className="h-auto min-w-0 shrink justify-start p-0 text-xs font-normal"
      onClick={() => onOpenAgent(id)}
    >
      <span className="truncate">{first.name}</span>
    </Button>
  ) : (
    <span className="truncate">{first.name}</span>
  );
  return (
    <div className="flex max-w-72 items-center gap-2 max-xl:max-w-48">
      <CellTooltip content={names} trigger={<span className="flex min-w-0">{name}</span>} />
      {agents.length > 1 && <span className="text-muted-foreground">+{agents.length - 1}</span>}
      {first.kind === "model" && <StatusBadge tone="neutral" label={t("agents.discovery.model")} />}
    </div>
  );
}

function LastSeenCell({ value, now }: { value: string; now: number }) {
  const { t, i18n: locale } = useTranslation();
  return (
    <CellTooltip
      content={formatFullTimestamp(new Date(value), "local", locale.language)}
      trigger={<span className="whitespace-nowrap">{relativeTime(value, now, t)}</span>}
    />
  );
}

function AddCell({ agent, source, onAdd }: AgentRow & Pick<ColumnDeps, "onAdd">) {
  const { t } = useTranslation();
  if (!onAdd || !source || !isUnmatched(agent)) return null;
  return (
    <div className="flex justify-end">
      <Button
        variant="outline"
        size="xs"
        aria-label={t("agents.discovery.addAgent", { name: agent.name })}
        onClick={() => onAdd({ agent, source })}
      >
        {t("agents.discovery.add")}
      </Button>
    </div>
  );
}

function sortHeader(key: "agent" | "account" | "litellmAgent" | "lastSeen"): ColumnDef<AgentRow>["header"] {
  return function SortHeader({ column }) {
    return <DataTableSortHeader column={column} title={i18n.t(`agents.discovery.columns.${key}`)} />;
  };
}

export const getAgentColumns = ({ now, ...actions }: ColumnDeps): ColumnDef<AgentRow>[] => [
  {
    id: "agent",
    accessorFn: (row) => row.agent.name.toLowerCase(),
    header: sortHeader("agent"),
    size: 300,
    cell: ({ row }) => <AgentNameCell {...row.original} />,
  },
  {
    id: "account",
    accessorFn: (row) => row.source?.name.toLowerCase() ?? "",
    header: sortHeader("account"),
    size: 180,
    meta: { className: "max-lg:hidden" },
    cell: ({ row: { original } }) =>
      original.source && (
        <CellTooltip
          content={`${original.source.name} · ${scopeOf(original.source)}`}
          trigger={<span className="block max-w-44 truncate max-xl:max-w-32">{original.source.name}</span>}
        />
      ),
  },
  {
    id: "litellm",
    accessorFn: (row) => MATCH_ORDER[matchOf(row.agent)],
    sortDescFirst: false,
    header: sortHeader("litellmAgent"),
    size: 260,
    cell: ({ row }) => <MatchCell {...row.original} {...actions} />,
  },
  {
    id: "last_seen",
    accessorFn: (row) => Date.parse(row.agent.last_seen),
    header: sortHeader("lastSeen"),
    size: 120,
    meta: { className: "max-xl:hidden" },
    cell: ({ row }) => <LastSeenCell value={row.original.agent.last_seen} now={now} />,
  },
  {
    id: "actions",
    header: () => <span className="sr-only">{i18n.t("agents.discovery.columns.actions")}</span>,
    size: 80,
    enableSorting: false,
    cell: ({ row }) => <AddCell {...row.original} onAdd={actions.onAdd} />,
  },
];
