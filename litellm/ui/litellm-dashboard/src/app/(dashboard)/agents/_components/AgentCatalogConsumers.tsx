import { Bot, Search, Users } from "lucide-react";
import { useEffect, useState } from "react";
import { useTranslation } from "react-i18next";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { backgroundFetchClient } from "@/lib/http/api";
import type { components } from "@/lib/http/schema";
import { formatNumberWithCommas } from "@/utils/dataUtils";

type AgentConsumersResponse = components["schemas"]["AgentConsumersResponse"];
type DiscoveredAgent = components["schemas"]["DiscoveredAgent"];

const belowCent = "<$0.01";
const money = (value: number) => (value > 0 && value < 0.01 ? belowCent : `$${formatNumberWithCommas(value, 2)}`);

function AgentConsumersPanel({ agentId }: { agentId: string }) {
  const { t } = useTranslation();
  const [data, setData] = useState<AgentConsumersResponse | null>(null);

  useEffect(() => {
    let active = true;
    backgroundFetchClient
      .GET("/v1/agents/{agent_id}/consumers", {
        params: { path: { agent_id: agentId } },
      })
      .then(({ data: payload }) => {
        if (active && payload) setData(payload);
      })
      .catch(() => undefined);
    return () => {
      active = false;
    };
  }, [agentId]);

  if (!data) return null;
  const empty = data.users.length === 0 && data.teams.length === 0 && data.team_members.length === 0;
  if (empty) {
    return <p className="mt-2 text-xs text-muted-foreground">{t("teams.agentBudgets.noConsumers")}</p>;
  }

  return (
    <div className="mt-3 grid gap-3 rounded-md bg-muted/40 p-3 md:grid-cols-3">
      <div>
        <p className="mb-1.5 text-xs font-medium text-muted-foreground">{t("teams.agentBudgets.usersColumn")}</p>
        <div className="space-y-1 text-xs tabular-nums">
          {data.users.map((row) => (
            <div key={row.user_id ?? "u"} className="flex justify-between gap-2">
              <span className="truncate font-mono">{row.user_id}</span>
              <span>
                {money(row.spend)} /{" "}
                {row.max_budget != null ? money(row.max_budget) : t("teams.agentBudgets.unlimited")}
              </span>
            </div>
          ))}
        </div>
      </div>
      <div>
        <p className="mb-1.5 text-xs font-medium text-muted-foreground">{t("teams.agentBudgets.teamsColumn")}</p>
        <div className="space-y-1 text-xs tabular-nums">
          {data.teams.map((row) => (
            <div key={row.team_id ?? "t"} className="flex justify-between gap-2">
              <span className="truncate font-mono">{row.team_id}</span>
              <span>
                {money(row.spend)} /{" "}
                {row.max_budget != null ? money(row.max_budget) : t("teams.agentBudgets.unlimited")}
              </span>
            </div>
          ))}
        </div>
      </div>
      <div>
        <p className="mb-1.5 text-xs font-medium text-muted-foreground">{t("teams.agentBudgets.membersColumn")}</p>
        <div className="space-y-1 text-xs tabular-nums">
          {data.team_members.map((row) => (
            <div key={`${row.team_id}-${row.user_id}`} className="flex justify-between gap-2">
              <span className="truncate font-mono">
                {row.user_id} ({row.team_id})
              </span>
              <span>
                {money(row.spend)} /{" "}
                {row.max_budget != null ? money(row.max_budget) : t("teams.agentBudgets.unlimited")}
              </span>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}

export function AgentCatalogConsumers() {
  const { t } = useTranslation();
  const [search, setSearch] = useState("");
  const [filter, setFilter] = useState<"all" | "registered" | "unregistered">("all");
  const [expanded, setExpanded] = useState<string | null>(null);
  const [catalogData, setCatalogData] = useState<DiscoveredAgent[]>([]);
  const trimmed = search.trim();

  useEffect(() => {
    let active = true;
    backgroundFetchClient
      .GET("/v1/agents/search", {
        params: { query: { search: trimmed || undefined, include_discovered: true, limit: 100 } },
      })
      .then(({ data }) => {
        if (active) setCatalogData(data ?? []);
      })
      .catch(() => {
        if (active) setCatalogData([]);
      });
    return () => {
      active = false;
    };
  }, [trimmed]);

  const rows = catalogData.filter((item) => {
    if (filter === "registered") return item.registered;
    if (filter === "unregistered") return !item.registered;
    return true;
  });

  const filterOptions = [
    { key: "all" as const, label: t("teams.agentBudgets.filterAll") },
    { key: "registered" as const, label: t("teams.agentBudgets.filterRegistered") },
    { key: "unregistered" as const, label: t("teams.agentBudgets.filterUnregistered") },
  ];

  return (
    <Card className="space-y-4 p-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="space-y-0.5">
          <div className="flex items-center gap-2 text-sm font-semibold">
            <Bot className="size-4 text-muted-foreground" />
            <span>{t("teams.agentBudgets.catalogTitle")}</span>
          </div>
          <p className="text-xs text-muted-foreground">{t("teams.agentBudgets.catalogDescription")}</p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <div className="relative">
            <Search className="pointer-events-none absolute left-2.5 top-2 size-4 text-muted-foreground" />
            <Input
              value={search}
              onChange={(event) => setSearch(event.target.value)}
              placeholder={t("teams.agentBudgets.searchPlaceholder")}
              className="h-8 w-64 pl-8"
            />
          </div>
          <div className="flex items-center gap-1">
            {filterOptions.map((option) => (
              <Button
                key={option.key}
                size="sm"
                type="button"
                variant={filter === option.key ? "default" : "outline"}
                onClick={() => setFilter(option.key)}
              >
                {option.label}
              </Button>
            ))}
          </div>
        </div>
      </div>

      {rows.length === 0 ? (
        <p className="text-sm text-muted-foreground">{t("teams.agentBudgets.empty")}</p>
      ) : (
        <div className="divide-y">
          {rows.map((agent) => {
            const isExpanded = expanded === agent.agent_id;
            const atLimit = agent.max_budget != null && agent.spend >= agent.max_budget;
            return (
              <div key={agent.agent_id} className="py-2.5">
                <div className="flex flex-wrap items-center justify-between gap-2 text-sm">
                  <div className="flex items-center gap-2">
                    <span className="font-medium">{agent.agent_name || agent.agent_id}</span>
                    <Badge variant={agent.registered ? "secondary" : "outline"}>
                      {agent.registered ? t("teams.agentBudgets.registered") : t("teams.agentBudgets.unregistered")}
                    </Badge>
                    {atLimit && <Badge variant="destructive">{t("teams.agentBudgets.atLimit")}</Badge>}
                  </div>
                  <div className="flex items-center gap-3 tabular-nums">
                    <span className="text-xs text-muted-foreground">
                      {t("teams.agentBudgets.userCount", { count: agent.user_count })} ·{" "}
                      {t("teams.agentBudgets.teamCount", { count: agent.team_count })}
                    </span>
                    <span>
                      {money(agent.spend)} /{" "}
                      {agent.max_budget != null ? money(agent.max_budget) : t("teams.agentBudgets.noCeiling")}
                      {agent.budget_duration ? ` (${agent.budget_duration})` : ""}
                    </span>
                    <Button
                      size="sm"
                      variant="outline"
                      type="button"
                      onClick={() => setExpanded(isExpanded ? null : agent.agent_id)}
                    >
                      <Users className="size-3.5" />
                      {isExpanded ? t("teams.agentBudgets.hideConsumers") : t("teams.agentBudgets.viewConsumers")}
                    </Button>
                  </div>
                </div>
                {isExpanded && <AgentConsumersPanel agentId={agent.agent_id} />}
              </div>
            );
          })}
        </div>
      )}
    </Card>
  );
}
