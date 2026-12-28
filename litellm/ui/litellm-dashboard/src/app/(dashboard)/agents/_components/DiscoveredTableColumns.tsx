"use client";

import type { ColumnDef } from "@tanstack/react-table";
import {
  CircleAlert,
  CircleCheck,
  CircleDashed,
  CircleHelp,
  Copy,
  ExternalLink,
  MoreHorizontal,
  Plus,
  type LucideIcon,
} from "lucide-react";
import { useTranslation } from "react-i18next";

import { Logo } from "@/components/molecules/logo/Logo";
import { DataTableSortHeader } from "@/components/shared/DataTable";
import { CellTooltip, formatFullTimestamp } from "@/components/shared/table_cells";
import { Badge } from "@/components/ui/badge";
import { Button, buttonVariants } from "@/components/ui/button";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import i18n from "@/i18n/i18n";
import { cn } from "@/lib/cva.config";
import { copyToClipboard } from "@/utils/dataUtils";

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

const MATCH_ORDER: Record<Match, number> = { none: 0, possible: 1, unchecked: 2, matched: 3 };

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
        className="block max-w-72 truncate text-sm font-medium text-foreground max-[1440px]:max-w-48 max-xl:max-w-28"
        title={agent.name}
      >
        {agent.name}
      </span>
    </div>
  );
}

const MATCH_ICON: Record<Match, { icon: LucideIcon; className: string }> = {
  matched: { icon: CircleCheck, className: "text-success" },
  possible: { icon: CircleHelp, className: "text-muted-foreground" },
  none: { icon: CircleDashed, className: "text-muted-foreground" },
  unchecked: { icon: CircleAlert, className: "text-muted-foreground" },
};

function MatchCell({ agent, agentId, onOpenAgent }: AgentRow & Pick<ColumnDeps, "agentId" | "onOpenAgent">) {
  const { t } = useTranslation();
  const match = matchOf(agent);
  const { icon: Icon, className } = MATCH_ICON[match];
  const { agents } = agent.registration;
  const first = match === "matched" || match === "possible" ? agents[0] : undefined;
  const id = first?.kind === "agent" ? agentId(first.name) : undefined;
  const names = agents
    .map(({ name, version }) => (version ? t("agents.discovery.versioned", { name, version }) : name))
    .join(t("agents.discovery.listSeparator"));

  function content() {
    if (!first) {
      const key = match === "unchecked" ? "unchecked" : "noneFound";
      return <span className="truncate text-muted-foreground">{t(`agents.discovery.${key}`)}</span>;
    }
    const name = id ? (
      <Button
        variant="link"
        className="h-auto min-w-0 shrink justify-start p-0 text-xs"
        onClick={() => onOpenAgent(id)}
      >
        <span className="truncate">{first.name}</span>
      </Button>
    ) : (
      <span className="truncate text-foreground">{first.name}</span>
    );
    return <CellTooltip content={names} trigger={<span className="flex min-w-0">{name}</span>} />;
  }

  return (
    <div className="flex max-w-72 flex-wrap items-center gap-x-1.5 gap-y-1 max-[1440px]:max-w-56 max-xl:max-w-40">
      <span className="flex max-w-full min-w-0 items-center gap-1.5">
        <Icon aria-hidden="true" className={cn("size-3.5 shrink-0", className)} />
        {content()}
        {first && agents.length > 1 && <span className="text-muted-foreground">+{agents.length - 1}</span>}
      </span>
      {first?.kind === "model" && (
        <Badge variant="outline" className="shrink-0 font-normal text-muted-foreground">
          {t("agents.discovery.model")}
        </Badge>
      )}
      {match === "possible" && (
        <Badge variant="outline" className="shrink-0 font-normal text-muted-foreground">
          {t("agents.discovery.possible")}
        </Badge>
      )}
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

function RowActions({ agent, source, agentId, onOpenAgent, onAdd }: AgentRow & Omit<ColumnDeps, "now">) {
  const { t } = useTranslation();
  const match = matchOf(agent);
  const first = match === "matched" ? agent.registration.agents[0] : undefined;
  const openId = first?.kind === "agent" ? agentId(first.name) : undefined;
  const target = source && isUnmatched(agent) ? { agent, source } : undefined;
  return (
    <div className="flex items-center justify-end gap-1">
      {onAdd && target && (
        <Button
          variant="outline"
          size="sm"
          className="h-7"
          aria-label={t("agents.discovery.addAgent", { name: agent.name })}
          onClick={() => onAdd(target)}
        >
          <Plus />
          {t("agents.discovery.add")}
        </Button>
      )}
      <DropdownMenu>
        <DropdownMenuTrigger
          aria-label={t("agents.discovery.actionsFor", { name: agent.name })}
          className={cn(buttonVariants({ variant: "ghost", size: "icon-sm" }), "text-muted-foreground")}
        >
          <MoreHorizontal className="size-4" />
        </DropdownMenuTrigger>
        <DropdownMenuContent align="end" className="w-44">
          <DropdownMenuItem onClick={() => void copyToClipboard(agent.external_id, t("agents.discovery.copied"))}>
            <Copy />
            {t("agents.discovery.copyId")}
          </DropdownMenuItem>
          {openId && (
            <DropdownMenuItem onClick={() => onOpenAgent(openId)}>
              <ExternalLink />
              {t("agents.discovery.openAgent")}
            </DropdownMenuItem>
          )}
        </DropdownMenuContent>
      </DropdownMenu>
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
    meta: { className: "max-lg:hidden" },
    cell: ({ row }) => <LastSeenCell value={row.original.agent.last_seen} now={now} />,
  },
  {
    id: "actions",
    header: () => <span className="sr-only">{i18n.t("agents.discovery.columns.actions")}</span>,
    size: 110,
    enableSorting: false,
    cell: ({ row }) => <RowActions {...row.original} {...actions} />,
  },
];
