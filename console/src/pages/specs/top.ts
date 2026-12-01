import type { PageSpec } from '../kit/types';
import { form, list, note, row, secretJson, text, unavailable, widget } from './helpers';
import { logs, spend } from './usage';

const KEYS = '/admin/v1/keys';
const REQUEST_LOGS = '/admin/v1/request-logs';
const ME_SERVERS = '/admin/v1/me/mcp-servers';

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
    client_config: unavailable('/admin/v1/me/mcp-servers/{id}/client-config'),
  },
  'mcp-oauth-callback': {
    exchange_and_close: unavailable('/admin/v1/mcp-oauth/callback'),
  },
  model_hub: {
    public_catalog_cards: unavailable('/public/model_hub'),
    table_view: unavailable('/public/model_hub_table'),
    works_without_login_when_enabled: unavailable('/public/model_hub'),
  },
  model_hub_table: {
    public_catalog_cards: unavailable('/public/model_hub'),
    table_view: unavailable('/public/model_hub_table'),
    works_without_login_when_enabled: unavailable('/public/model_hub'),
  },
};
