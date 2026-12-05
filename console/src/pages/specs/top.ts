import type { PageSpec } from '../kit/types';
import { form, list, note, report, row, secretJson, text, widget } from './helpers';
import { logs, spend } from './usage';

const KEYS = '/admin/v1/keys';
const REQUEST_LOGS = '/admin/v1/request-logs';
const ME_SERVERS = '/admin/v1/me/mcp-servers';

const PUBLIC_HUB = '/public/model_hub';

/** The public catalog, read without a session while the hub settings switch it on (a catalog that is
 * off answers 404, which the page shows as the failure it is). The cards and the table read the
 * same route: the gateway has one catalog, not one per view. The cards also show the public
 * agents, MCP servers and skills, each hub behind its own switch. */
const modelHub: PageSpec = {
  public_catalog_cards: [
    list(PUBLIC_HUB, { items: 'items', idField: 'model_group', columns: ['model_group', 'providers', 'health'] }),
    list('/public/agent_hub', { items: 'items', idField: 'name', columns: ['name', 'description', 'url', 'version'] }),
    list('/public/mcp_hub', { items: 'items', idField: 'name', columns: ['name', 'description', 'url'] }),
    list('/public/skill_hub', { items: 'plugins', idField: 'name', columns: ['name', 'version', 'description'] }),
  ],
  table_view: list(PUBLIC_HUB, { items: 'items', idField: 'model_group', columns: ['model_group', 'providers', 'health'] }),
  works_without_login_when_enabled: report(`${PUBLIC_HUB}/info`),
};

/** The top-level pages whose functions are lists and forms over management routes. The pages with
 * an interface of their own (login, onboarding, chat, models, change-password, moyai) are
 * components, see `registry`. */
export const topSpecs: Readonly<Record<string, PageSpec>> = {
  'chat-api-keys': {
    list: list(`${KEYS}?owner=me`, { columns: ['id', 'name', 'state', 'prefix', 'expires_at'] }),
    create: form('create', {
      method: 'POST',
      path: KEYS,
      needs: 'keys:write',
      secret: 'secret',
      fields: [
        { name: 'name', required: true },
        { name: 'team_id', required: true },
        { name: 'scopes', type: 'list', required: true },
      ],
    }),
    revoke: list(`${KEYS}?owner=me`, {
      columns: ['id', 'name', 'state'],
      rowActions: [row('revoke', 'POST', `${KEYS}/{id}/revoke`, { confirm: true, needs: 'keys:write' })],
    }),
  },
  'chat-usage': {
    my_usage: spend('/admin/v1/spend?scope_type=user&scope_id=me'),
    budget_remaining: list('/admin/v1/budget-balances?scope=me'),
  },
  'chat-integrations': {
    setup_instructions: note('pages.chat-integrations.setup_text'),
    one_click_key_with_integration_prefix: form('create', {
      method: 'POST',
      path: KEYS,
      needs: 'keys:write',
      secret: 'secret',
      prefix: { field: 'name', value: 'integration-' },
      fields: [
        { name: 'name', required: true },
        { name: 'team_id', required: true },
        { name: 'scopes', type: 'list', required: true },
      ],
    }),
  },
  'chat-logs': {
    my_request_logs: logs(`${REQUEST_LOGS}?user_id=me`),
  },
  // One component: the connection table starts the device flow, polls it and disconnects.
  'chat-credentials': {
    list_connections: widget('provider_connections'),
  },
  connect: {
    pick_server: list(ME_SERVERS, {
      idField: 'server_id',
      columns: ['server_id', 'name', 'transport', 'credential', 'missing_variables'],
    }),
    per_server_oauth_or_byok: [
      form('store_key', {
        method: 'PUT',
        path: `${ME_SERVERS}/{server_id}/credential`,
        needs: 'mcp:manage_own_credential',
        fields: [text('server_id', true), { name: 'key', label: 'mcp_key', type: 'password', required: true }],
      }),
      form('store_variables', {
        method: 'PUT',
        path: `${ME_SERVERS}/{server_id}/variables`,
        needs: 'mcp:manage_own_credential',
        fields: [text('server_id', true), secretJson('values', true)],
      }),
      list(ME_SERVERS, {
        idField: 'server_id',
        columns: ['server_id', 'name', 'credential'],
        rowActions: [
          row('remove_key', 'DELETE', `${ME_SERVERS}/{server_id}/credential`, {
            confirm: true,
            needs: 'mcp:manage_own_credential',
          }),
          row('disconnect_oauth', 'DELETE', `${ME_SERVERS}/{server_id}/oauth-credential`, {
            confirm: true,
            needs: 'mcp:manage_own_credential',
          }),
          row('clear_variables', 'DELETE', `${ME_SERVERS}/{server_id}/variables`, {
            confirm: true,
            needs: 'mcp:manage_own_credential',
          }),
        ],
      }),
    ],
    client_config: widget('client_config'),
  },
  model_hub: modelHub,
  model_hub_table: modelHub,
};
