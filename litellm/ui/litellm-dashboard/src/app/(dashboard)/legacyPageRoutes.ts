import { uiHref } from "@/utils/uiHref";

const LEGACY_PAGE_ROUTES: ReadonlyMap<string, string> = new Map(
  Object.entries({
    home: "home",
    "api-keys": "api-keys",
    models: "models-and-endpoints",
    "llm-playground": "playground",
    projects: "projects",
    chat: "chat",
    conversations: "conversations",
    "access-groups": "access-groups",
    budgets: "budgets",
    customers: "customers",
    workflows: "workflows",
    "guardrails-monitor": "guardrails-monitor",
    "mcp-servers": "mcp-servers",
    "search-tools": "search-tools",
    "tag-management": "tag-management",
    "vector-stores": "vector-stores",
    memory: "memory",
    artifacts: "artifacts",
    policies: "policies",
    guardrails: "guardrails",
    prompts: "prompts",
    "tool-policies": "tool-policies",
    skills: "skills",
    "claude-code-plugins": "skills",
    caching: "caching",
    "cost-tracking": "cost-tracking",
    "transform-request": "transform-request",
    "ui-theme": "ui-theme",
    telemetry: "telemetry",
    logs: "logs",
    alerts: "alerts",
    lens: "lens",
    "lens-settings": "lens-settings",
    "admin-panel": "admin-panel",
    "logging-and-alerts": "logging-and-alerts",
    "model-hub-table": "model-hub-table",
    new_usage: "usage",
    usage: "usage",
    "cost-optimization": "cost-optimization",
    "model-insights": "usage",
    agents: "agents",
    "agent-policies": "agent-policies",
    "router-settings": "router-settings",
    users: "users",
    teams: "teams",
    organizations: "organizations",
  }),
);

export function legacyPageRedirectHref(searchParams: URLSearchParams): string | null {
  const page = searchParams.get("page");
  const route = page === null ? undefined : LEGACY_PAGE_ROUTES.get(page);
  if (route === undefined) return null;
  const rest = new URLSearchParams(searchParams);
  rest.delete("page");
  const query = rest.toString();
  return query ? `${uiHref(route)}?${query}` : uiHref(route);
}
