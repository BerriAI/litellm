/** Old `?page=<name>` bookmarks of the previous console and the page each one now opens. */
const LEGACY_PAGE_ROUTES: ReadonlyMap<string, string> = new Map(
  Object.entries({
    home: 'home',
    'api-keys': 'api-keys',
    models: 'models-and-endpoints',
    api_ref: 'api-reference',
    'api-reference': 'api-reference',
    'llm-playground': 'playground',
    projects: 'projects',
    chat: 'chat',
    'access-groups': 'access-groups',
    budgets: 'budgets',
    workflows: 'workflows',
    'guardrails-monitor': 'guardrails-monitor',
    'mcp-servers': 'mcp-servers',
    'search-tools': 'search-tools',
    'tag-management': 'tag-management',
    'vector-stores': 'vector-stores',
    memory: 'memory',
    policies: 'policies',
    guardrails: 'guardrails',
    prompts: 'prompts',
    'tool-policies': 'tool-policies',
    skills: 'skills',
    'claude-code-plugins': 'skills',
    caching: 'caching',
    'cost-tracking': 'cost-tracking',
    'transform-request': 'transform-request',
    'ui-theme': 'ui-theme',
    telemetry: 'telemetry',
    logs: 'logs',
    lens: 'lens',
    'admin-panel': 'admin-panel',
    'logging-and-alerts': 'logging-and-alerts',
    'model-hub-table': 'model-hub-table',
    new_usage: 'usage',
    usage: 'usage',
    'cost-optimization': 'cost-optimization',
    'model-insights': 'model-insights',
    agents: 'agents',
    'router-settings': 'router-settings',
    users: 'users',
    teams: 'teams',
    organizations: 'organizations',
  }),
);

/** The in-app path an old `?page=` bookmark maps to, with its other query parameters kept. */
export function legacyPageRedirect(search: URLSearchParams): string | undefined {
  const page = search.get('page');
  const route = page === null ? undefined : LEGACY_PAGE_ROUTES.get(page);
  if (route === undefined) return undefined;
  const rest = new URLSearchParams(search);
  rest.delete('page');
  const query = rest.toString();
  return query === '' ? `/${route}` : `/${route}?${query}`;
}
