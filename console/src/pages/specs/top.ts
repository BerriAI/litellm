import type { PageSpec } from '../kit/types';
import { form, list, note, row, unavailable } from './helpers';

const KEYS = '/admin/v1/keys';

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
    my_usage: unavailable('/admin/v1/spend?scope=me'),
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
    my_request_logs: unavailable('/admin/v1/request-logs?user_id=me'),
  },
  'chat-credentials': {
    list_connections: unavailable('/admin/v1/me/provider-connections'),
    start_device_flow: unavailable('/admin/v1/me/provider-connections/{id}/device-flow'),
    poll_states: unavailable('/admin/v1/me/provider-connections/{id}'),
    disconnect: unavailable('/admin/v1/me/provider-connections/{id}'),
  },
  connect: {
    pick_server: unavailable('/admin/v1/me/mcp-servers'),
    per_server_oauth_or_byok: unavailable('/admin/v1/me/mcp-servers/{id}/authorize'),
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
