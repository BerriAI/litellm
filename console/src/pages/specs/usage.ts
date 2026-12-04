import type { ListPanel, PageSpec, WindowSpec } from '../kit/types';
import { form, id, list, names, note, num, remove, report, row, text, widget } from './helpers';

/** Contracts below mirror feature/p10-reqlogs (request-logs, sessions, analytics), feature/p10-spend
 * (spend, spend exports) and feature/p10-tenancy (audit-logs, deleted keys and teams); the generated
 * `schema.d.ts` has these routes only after those branches merge. */

const REQUEST_LOGS = '/admin/v1/request-logs';
const SUBSCRIPTION_ACCOUNTS = '/admin/v1/subscription-accounts';
const SHADOW_EVALS = '/admin/v1/shadow-evals';

/** Analytics days, `to` included; the leak reports reach back at most 31 days. */
export const DAYS: WindowSpec = { days: 7, maxDays: 366, inclusive: true };
const MONTH: WindowSpec = { days: 7, maxDays: 31, inclusive: true };
/** Spend rollups: `[from, to)` of whole days. */
const SPEND: WindowSpec = { days: 30, maxDays: 366 };
/** Request logs: instants, at most 31 days (a window over 7 days needs a narrowing filter). */
const INSTANTS: WindowSpec = { days: 1, maxDays: 31, timestamps: true };

const LOG_COLUMNS = [
  'request_id',
  'started_at',
  'outcome',
  'http_status',
  'requested_model',
  'provider',
  'route_family',
  'duration_ms',
  'key_prefix',
  'session_id',
  'trace_id',
  'sample_weight',
  'sampled',
];

const LOG_FILTERS = [
  'org_id',
  'team_id',
  'key_id',
  'user_id',
  'model_group_id',
  'provider',
  'route_family',
  'outcome',
  'http_status',
  'session_id',
  'tag',
  'guardrail_id',
  'tool',
  'min_duration_ms',
  'request_id_prefix',
  'trace_id',
];

const DETAIL = {
  path: `${REQUEST_LOGS}/{request_id}`,
  body: { path: `${REQUEST_LOGS}/{request_id}/body`, needs: 'request_logs:read_body' },
};

const SAMPLED = { field: 'sampled', text: 'logs.sampled_notice' };

/** The request logs of one session: the route takes no window, a session is read whole. */
const sessionLogs = (): ListPanel =>
  list('/admin/v1/sessions/{session_id}/request-logs', { idField: 'request_id', columns: LOG_COLUMNS, detail: DETAIL, flag: SAMPLED });

/** Request logs of one narrowing, with each row's detail and, for who may read bodies, its body. */
export const logs = (path: string, rest: Omit<ListPanel, 'kind' | 'path'> = {}): ListPanel =>
  list(path, { idField: 'request_id', columns: LOG_COLUMNS, window: INSTANTS, detail: DETAIL, flag: SAMPLED, ...rest });

export const spend = (
  path = '/admin/v1/spend?scope_type={scope_type}&scope_id={scope_id}',
): ListPanel =>
  list(path, {
    idField: 'resource_id',
    filters: ['group_by', 'granularity'],
    columns: [
      'period_start',
      'resource_kind',
      'resource_id',
      'provider',
      'user_id',
      'cost',
      'metered_only_cost',
      'requests',
      'input_tokens',
      'output_tokens',
      'cache_read_tokens',
      'cache_write_tokens',
    ],
    window: SPEND,
  });

/** Usage, log and analytics pages. */
export const usageSpecs: Readonly<Record<string, PageSpec>> = {
  home: {
    overview_cards: report('/admin/v1/analytics/overview', { window: { ...DAYS, fixed: true } }),
    recent_requests: list(`${REQUEST_LOGS}?limit=10`, {
      idField: 'request_id',
      columns: ['request_id', 'started_at', 'outcome', 'http_status', 'requested_model', 'provider', 'duration_ms'],
      window: { days: 6, maxDays: 31, timestamps: true, fixed: true },
    }),
    bundled_release_notes_without_network: widget('release_notes'),
  },
  usage: {
    cost_models_keys_users_mcp_endpoints_errors_tabs: [
      spend(),
      report('/admin/v1/analytics/requests', { filters: ['group_by'], window: DAYS }),
      report('/admin/v1/analytics/errors', { window: DAYS }),
      report('/admin/v1/analytics/tools', { window: DAYS }),
    ],
    entity_views_team_org_tag_customer_agent: [
      spend(),
      report('/admin/v1/analytics/tags', { window: DAYS }),
      note('usage.agent_spend_note'),
    ],
    user_agent_analytics: report('/admin/v1/analytics/user-agents', { window: DAYS }),
    subscription_accounts: [
      report(`${SUBSCRIPTION_ACCOUNTS}/usage`, { filters: ['start_date', 'end_date'] }),
      list(SUBSCRIPTION_ACCOUNTS, {
        columns: ['id', 'name', 'provider', 'account_id', 'label', 'monthly_fee', 'currency', 'billing_period_start', 'org_id', 'version'],
        create: {
          method: 'POST',
          path: SUBSCRIPTION_ACCOUNTS,
          needs: 'subscription_accounts:write',
          fields: [
            text('name', true),
            text('provider', true),
            text('account_id', true),
            text('label'),
            text('monthly_fee', true),
            text('currency'),
            text('billing_period_start', true),
            text('org_id'),
          ],
        },
        rowActions: [
          row('delete', 'DELETE', `${SUBSCRIPTION_ACCOUNTS}/{id}`, {
            confirm: true,
            etagFrom: `${SUBSCRIPTION_ACCOUNTS}/{id}`,
            needs: 'subscription_accounts:write',
          }),
        ],
      }),
      form('save', {
        method: 'PATCH',
        path: `${SUBSCRIPTION_ACCOUNTS}/{id}`,
        etagFrom: `${SUBSCRIPTION_ACCOUNTS}/{id}`,
        needs: 'subscription_accounts:write',
        fields: [id, text('name'), text('label'), text('monthly_fee'), text('currency'), text('billing_period_start')],
      }),
    ],
    export_with_progress: widget('spend_export', 'spend:read'),
  },
  'model-insights': {
    daily_weekly_share_and_change: report('/admin/v1/analytics/model-insights', {
      filters: ['granularity'],
      window: { days: 30, maxDays: 366, inclusive: true },
    }),
  },
  logs: {
    request_logs_filter_detail_session_body_permission: [
      note('logs.cost_display_note'),
      logs(REQUEST_LOGS, { filters: LOG_FILTERS }),
      sessionLogs(),
    ],
    audit_logs: list('/admin/v1/audit-logs', {
      filters: ['org_id', 'actor_id', 'target_kind', 'target_id', 'action'],
      columns: ['id', 'at', 'actor_kind', 'actor_id', 'action', 'target_kind', 'target_id', 'org_id'],
      window: { days: 7, maxDays: 31, timestamps: true },
    }),
    deleted_keys: list('/admin/v1/keys?state=deleted', { columns: ['id', 'name', 'state', 'team_id', 'prefix', 'expires_at'] }),
    deleted_teams: list('/admin/v1/teams?state=deleted'),
    sampled_data_notice: note('logs.sampled_notice'),
  },
  'cost-optimization': {
    usage_tab: report('/admin/v1/analytics/model-insights', { window: { days: 30, maxDays: 366, inclusive: true } }),
    prompt_caching_leaks: [
      report('/admin/v1/analytics/prompt-caching', { window: MONTH }),
      report('/admin/v1/analytics/prompt-caching/leaky-keys', { window: MONTH }),
    ],
    prompt_compression: list('/admin/v1/plugins', {
      columns: ['id', 'kind', 'enabled', 'position', 'owner_org', 'credential_id', 'version'],
      create: {
        method: 'POST',
        path: '/admin/v1/plugins',
        needs: 'plugins:write',
        fields: [
          { name: 'kind', required: true },
          { name: 'position', type: 'number', required: true },
          { name: 'params', type: 'json' },
          { name: 'credential_id' },
          { name: 'owner_org' },
        ],
      },
      rowActions: [
        {
          key: 'delete',
          method: 'DELETE',
          path: '/admin/v1/plugins/{id}',
          confirm: true,
          etagFrom: '/admin/v1/plugins/{id}',
          needs: 'plugins:write',
        },
      ],
    }),
    router_benchmarks: report('/admin/v1/router-profiles/{id}/benchmarks', {
      filters: ['start_date', 'end_date', 'api_key_id', 'user_id'],
    }),
    // No `needs`: the gateway decides who may start or stop a job and refuses everyone else.
    shadow_eval: list(SHADOW_EVALS, {
      columns: ['id', 'direction', 'router_group_ids', 'models', 'judge_model', 'shadow_percentage', 'active', 'created_at', 'org_id'],
      create: {
        method: 'POST',
        path: SHADOW_EVALS,
        fields: [
          names('router_names'),
          text('shadow_percentage', true),
          text('direction'),
          text('org_id'),
          names('key_ids'),
          names('team_ids'),
          names('user_ids'),
          text('baseline_model'),
          text('judge_model'),
          num('duration_days'),
          text('max_budget'),
          names('models'),
        ],
      },
      rowActions: [row('stop', 'POST', `${SHADOW_EVALS}/{id}/stop`, { confirm: true })],
    }),
  },
  'guardrails-monitor': {
    overview: report('/admin/v1/analytics/guardrails', { window: DAYS }),
    detail_and_distribution: report('/admin/v1/analytics/guardrails/{id}', { window: DAYS }),
    log_drilldown: logs(`${REQUEST_LOGS}?guardrail_id={guardrail_id}`),
    // Frontend only, kept in this browser (user ruling 2026-12-04).
    evaluation_settings: widget('evaluation_settings'),
    compliance_checks: report('/admin/v1/compliance/{regulation}?request_id={request_id}'),
  },
  'tool-policies': {
    registry_and_default_policy: [
      list('/admin/v1/tools', {
        filters: ['name'],
        columns: ['id', 'name', 'kind', 'server_id', 'owner_org', 'policy'],
      }),
      report('/admin/v1/tools/policy-options'),
      // The first policy of a tool is set without a version; a policy is replaced at the version read.
      form('set_policy', {
        method: 'PUT',
        path: '/admin/v1/tools/{id}/policy',
        needs: 'tools:write',
        fields: [{ name: 'id', required: true }, { name: 'policy', required: true }],
      }),
      form('replace_policy', {
        method: 'PUT',
        path: '/admin/v1/tools/{id}/policy',
        ifMatchFrom: 'version',
        needs: 'tools:write',
        fields: [
          { name: 'id', required: true },
          { name: 'version', type: 'number', required: true },
          { name: 'policy', required: true },
        ],
      }),
    ],
    per_key_team_overrides: list('/admin/v1/tools/{tool_id}/overrides', {
      columns: ['id', 'target', 'policy', 'version'],
      create: {
        method: 'POST',
        path: '/admin/v1/tools/{tool_id}/overrides',
        needs: 'tools:write',
        fields: [{ name: 'key_id' }, { name: 'team_id' }, { name: 'policy', required: true }],
      },
      rowActions: [remove('/admin/v1/tools/{tool_id}/overrides/{id}', 'tools:write')],
    }),
    detail_logs_and_spend: [
      report('/admin/v1/analytics/tools', { window: DAYS }),
      logs(`${REQUEST_LOGS}?tool={tool}`),
    ],
  },
  lens: {
    basic_trace_browser_by_trace_id_and_session: [
      logs(`${REQUEST_LOGS}?trace_id={trace_id}`),
      sessionLogs(),
    ],
    jump_to_own_otel_backend_via_template: widget('trace_link'),
  },
};
