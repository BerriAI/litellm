import type { Panel, PageSpec } from '../kit/types';
import { form, id, json, list, names, num, remove, report, row, secretJson, setting, text, widget } from './helpers';

const GROUPS = '/admin/v1/model-groups';
const DEPLOYMENTS = '/admin/v1/deployments';
const CREDENTIALS = '/admin/v1/credentials';
const CATALOG = '/admin/v1/catalog-versions';
const PASSTHROUGH = '/admin/v1/passthrough-endpoints';
const ROUTER_PROFILES = '/admin/v1/router-profiles';
const ADJUSTMENTS = '/admin/v1/cost-adjustments';
const OVERRIDES = '/admin/v1/price-overrides';
const KEYS = '/admin/v1/keys';

/** Contracts below mirror the route handlers of feature/p10-models (model groups, deployments,
 * credentials, routing, pricing, catalog, passthrough), feature/p10-ops (health, cache) and
 * feature/p10-spend (spend), and feature/p10-reqlogs (analytics); the generated `schema.d.ts` has
 * these routes only after those branches merge. */

/** Versions of the price catalog: read by both pages, switched on cost tracking only. */
const catalogList = (switching: boolean): Panel =>
  list(CATALOG, {
    filters: ['doc_kind'],
    columns: ['id', 'doc_kind', 'is_active', 'source', 'source_url', 'entry_count', 'created_at', 'activated_at'],
    ...(switching
      ? {
          rowActions: [
            { ...row('activate', 'POST', `${CATALOG}/{id}/activate`, { needs: 'catalog:write' }), rowFields: ['doc_kind'] },
            {
              ...row('rollback', 'POST', `${CATALOG}/{id}/rollback`, { confirm: true, needs: 'catalog:write' }),
              rowFields: ['doc_kind'],
            },
          ],
        }
      : {}),
  });

const refreshCatalog = form('refresh', { method: 'POST', path: '/admin/v1/catalog-versions:refresh', needs: 'catalog:write' });

/** Models, routing and pricing pages. */
export const modelSpecs: Readonly<Record<string, PageSpec>> = {
  'models-and-endpoints': {
    group_and_deployment_crud_enable_disable: [
      list(GROUPS, {
        columns: ['id', 'name', 'kind', 'visibility', 'owner_org_id', 'aliases', 'version'],
        create: {
          method: 'POST',
          path: GROUPS,
          needs: 'models:write',
          fields: [text('name', true), text('owner_org_id'), names('aliases'), text('kind'), text('visibility')],
        },
        rowActions: [remove(`${GROUPS}/{id}`, 'models:write')],
      }),
      form('set_aliases', {
        method: 'PUT',
        path: `${GROUPS}/{id}/aliases`,
        etagFrom: `${GROUPS}/{id}`,
        needs: 'models:write',
        fields: [id, { name: 'aliases', type: 'list', required: true }],
      }),
      list(DEPLOYMENTS, {
        filters: ['group_id'],
        columns: ['id', 'model_group_id', 'provider', 'upstream_model', 'state', 'weight', 'region', 'credential_id', 'version'],
        create: {
          method: 'POST',
          path: DEPLOYMENTS,
          needs: 'models:write',
          fields: [
            text('group_id', true),
            text('provider', true),
            json('endpoint', true),
            text('upstream_model', true),
            text('credential_id'),
            num('weight'),
            text('region'),
            names('tags'),
            num('rpm'),
            num('tpm'),
          ],
        },
        rowActions: [
          row('enable', 'POST', `${DEPLOYMENTS}/{id}/enable`, { etagFrom: `${DEPLOYMENTS}/{id}`, needs: 'models:write' }),
          row('disable', 'POST', `${DEPLOYMENTS}/{id}/disable`, { etagFrom: `${DEPLOYMENTS}/{id}`, needs: 'models:write' }),
          row('delete', 'DELETE', `${DEPLOYMENTS}/{id}`, { confirm: true, etagFrom: `${DEPLOYMENTS}/{id}`, needs: 'models:write' }),
        ],
      }),
      form('save', {
        method: 'PATCH',
        path: `${DEPLOYMENTS}/{id}`,
        etagFrom: `${DEPLOYMENTS}/{id}`,
        needs: 'models:write',
        fields: [id, text('provider'), text('upstream_model'), text('credential_id'), num('weight'), text('region'), names('tags'), num('rpm'), num('tpm')],
      }),
    ],
    credentials_without_payload_readback: [
      list(CREDENTIALS, {
        columns: ['id', 'name', 'kind', 'owner_org_id', 'allowed_provider', 'allowed_origins', 'version'],
        create: {
          method: 'POST',
          path: CREDENTIALS,
          needs: 'credentials:write',
          fields: [
            text('name', true),
            text('kind', true),
            secretJson('payload', true),
            text('owner_org_id'),
            text('allowed_provider'),
            names('allowed_origins'),
          ],
        },
        rowActions: [remove(`${CREDENTIALS}/{id}`, 'credentials:write')],
      }),
      form('rename', {
        method: 'PATCH',
        path: `${CREDENTIALS}/{id}`,
        etagFrom: `${CREDENTIALS}/{id}`,
        needs: 'credentials:write',
        fields: [id, text('name', true)],
      }),
      form('replace_payload', {
        method: 'PATCH',
        path: `${CREDENTIALS}/{id}`,
        etagFrom: `${CREDENTIALS}/{id}`,
        needs: 'credentials:write',
        fields: [id, secretJson('payload', true)],
      }),
      list(`${CREDENTIALS}/{id}/usage`, { idField: 'deployment_id' }),
    ],
    health_manual_latest_history: [
      list('/admin/v1/health/latest', {
        idField: 'deployment_id',
        columns: ['deployment_id', 'model_group_id', 'status', 'latency_ms', 'breaker', 'source', 'checked_at', 'error_class'],
        rowActions: [row('check', 'POST', '/admin/v1/deployments/{deployment_id}/health-checks', { needs: 'health:run' })],
      }),
      list(`${DEPLOYMENTS}/{id}/health-checks`, {
        idField: 'check_id',
        filters: ['source'],
        columns: ['check_id', 'checked_at', 'source', 'status', 'latency_ms', 'error_class', 'error_message'],
      }),
    ],
    test_connection: [
      form('test', { method: 'POST', path: `${DEPLOYMENTS}/{id}/test-connection`, needs: 'models:write', fields: [id] }),
      form('test_draft', {
        method: 'POST',
        path: '/admin/v1/deployments:test-connection',
        needs: 'models:write',
        fields: [
          text('provider', true),
          json('endpoint', true),
          { name: 'credential_secret', type: 'password' },
          text('owner_org_id'),
        ],
      }),
    ],
    catalog_source_and_reload: [catalogList(false), refreshCatalog],
    per_group_routing_policy_and_fallbacks: [
      setting(`${GROUPS}/{id}/routing-policy`, { value: 'routing_policy', version: 'version', needs: 'routing:write' }),
      setting(`${GROUPS}/{id}/fallbacks`, { version: 'version', omit: ['version'], needs: 'routing:write' }),
    ],
    smart_router_config_test_validate: [
      list(ROUTER_PROFILES, {
        columns: ['id', 'name', 'kind', 'default_target', 'tags', 'org_id', 'version'],
        create: {
          method: 'POST',
          path: ROUTER_PROFILES,
          needs: 'router_profiles:write',
          fields: [text('name', true), text('kind', true), json('config', true), text('default_target'), names('tags'), text('org_id')],
        },
        rowActions: [
          row('delete', 'DELETE', `${ROUTER_PROFILES}/{id}`, {
            confirm: true,
            etagFrom: `${ROUTER_PROFILES}/{id}`,
            needs: 'router_profiles:write',
          }),
        ],
      }),
      form('save', {
        method: 'PATCH',
        path: `${ROUTER_PROFILES}/{id}`,
        etagFrom: `${ROUTER_PROFILES}/{id}`,
        needs: 'router_profiles:write',
        fields: [id, text('name'), json('config'), text('default_target'), names('tags')],
      }),
      form('validate', {
        method: 'POST',
        path: `${ROUTER_PROFILES}/validate`,
        needs: 'router_profiles:write',
        fields: [text('kind', true), json('config', true), text('default_target'), text('org_id')],
      }),
      // No `needs`: a team administrator tests in their own team; the gateway refuses everyone else.
      form('test_routing', {
        method: 'POST',
        path: `${ROUTER_PROFILES}/test-routing`,
        fields: [
          text('model', true),
          text('team_id', true),
          text('prompt'),
          json('messages'),
          json('system'),
          { name: 'tools', label: 'routing_tools', type: 'json' },
        ],
      }),
    ],
    passthrough_endpoints: [
      list(PASSTHROUGH, {
        columns: ['id', 'path', 'target', 'auth', 'cost_per_request', 'max_cost_per_request', 'price_unstated', 'methods', 'org_id', 'version'],
        create: {
          method: 'POST',
          path: PASSTHROUGH,
          needs: 'passthrough:write',
          fields: [
            text('path', true),
            text('target', true),
            text('credential_id'),
            text('auth'),
            text('cost_per_request', true),
            text('max_cost_per_request'),
            names('methods'),
            names('allowed_headers'),
            num('body_limit_bytes'),
            json('usage_parser'),
            text('org_id'),
          ],
        },
        rowActions: [
          row('delete', 'DELETE', `${PASSTHROUGH}/{id}`, { confirm: true, etagFrom: `${PASSTHROUGH}/{id}`, needs: 'passthrough:write' }),
        ],
      }),
      form('save', {
        method: 'PATCH',
        path: `${PASSTHROUGH}/{id}`,
        etagFrom: `${PASSTHROUGH}/{id}`,
        needs: 'passthrough:write',
        fields: [id, text('path'), text('target'), text('credential_id'), text('auth'), text('cost_per_request'), text('max_cost_per_request'), names('methods'), names('allowed_headers')],
      }),
      form('allow_routes', {
        method: 'PATCH',
        path: `${KEYS}/{id}`,
        etagFrom: `${KEYS}/{id}`,
        needs: 'keys:write',
        widens: 'passthrough_route_acl',
        fields: [id, { name: 'allowed_passthrough_routes', type: 'list', required: true }],
      }),
      form('deny_routes', {
        method: 'PATCH',
        path: `${KEYS}/{id}`,
        etagFrom: `${KEYS}/{id}`,
        needs: 'keys:write',
        fields: [id, { name: 'denied_passthrough_routes', type: 'list', required: true }],
      }),
    ],
    team_model_aliases: form('save', {
      method: 'PATCH',
      path: '/admin/v1/teams/{id}',
      etagFrom: '/admin/v1/teams/{id}',
      needs: 'teams:write',
      fields: [id, { name: 'model_aliases', type: 'json', required: true }],
    }),
    access_group_assignment: [
      list('/admin/v1/access-groups', { columns: ['id', 'name', 'description', 'owner_org_id', 'version'] }),
      form('set_members', {
        method: 'PUT',
        path: '/admin/v1/access-groups/{id}/members',
        etagFrom: '/admin/v1/access-groups/{id}',
        needs: 'access_groups:write',
        fields: [id, names('model_group_ids'), names('mcp_server_ids')],
      }),
    ],
    k8s_pods_poll_every_10s: list(`${DEPLOYMENTS}/{id}/k8s-pods`, { poll: 10 }),
    per_model_spend: list('/admin/v1/spend?scope_type={scope_type}&scope_id={scope_id}&group_by=resource', {
      idField: 'resource_id',
      columns: ['period_start', 'resource_kind', 'resource_id', 'provider', 'cost', 'requests', 'input_tokens', 'output_tokens'],
      window: { days: 30, maxDays: 366 },
    }),
  },
  'router-settings': {
    global_defaults: setting('/admin/v1/routing-defaults', { value: 'value', version: 'version', needs: 'routing:write' }),
    fields_schema: list('/admin/v1/meta/routing-fields'),
  },
  'cost-tracking': {
    margin_and_discount: [
      list(ADJUSTMENTS, {
        columns: ['id', 'provider', 'model_group_id', 'margin', 'discount', 'effective_from', 'effective_to', 'version'],
        create: {
          method: 'POST',
          path: ADJUSTMENTS,
          needs: 'pricing:write',
          fields: [text('provider'), text('model_group_id'), text('margin'), text('discount'), text('effective_from', true), text('effective_to')],
        },
        rowActions: [remove(`${ADJUSTMENTS}/{id}`, 'pricing:write')],
      }),
      form('save', {
        method: 'PATCH',
        path: `${ADJUSTMENTS}/{id}`,
        etagFrom: `${ADJUSTMENTS}/{id}`,
        needs: 'pricing:write',
        fields: [id, text('margin'), text('discount'), text('effective_from'), text('effective_to')],
      }),
    ],
    block_unpriced_models_switch: setting('/admin/v1/settings/pricing', {
      value: 'value',
      version: 'version',
      needs: 'settings:write',
    }),
    cost_estimator: form('estimate_cost', {
      method: 'POST',
      path: '/admin/v1/pricing/estimate',
      needs: 'pricing:read',
      fields: [text('model', true), text('provider'), text('model_group_id'), text('org_id'), json('usage', true), text('at'), json('price_version')],
    }),
    price_overrides: [
      list(OVERRIDES, {
        idField: 'key',
        filters: ['org_id'],
        create: {
          method: 'POST',
          path: OVERRIDES,
          needs: 'pricing:write',
          fields: [text('key', true), json('price', true), text('org_id')],
        },
      }),
      form('edit', { method: 'PATCH', path: `${OVERRIDES}/{key}`, needs: 'pricing:write', fields: [text('key', true), json('price', true)] }),
      form('edit_org', {
        method: 'PATCH',
        path: `${OVERRIDES}/{key}?org_id={org_id}`,
        needs: 'pricing:write',
        fields: [text('key', true), text('org_id', true), json('price', true)],
      }),
      form('remove', { method: 'DELETE', path: `${OVERRIDES}/{key}`, needs: 'pricing:write', fields: [text('key', true)] }),
      form('remove_org', {
        method: 'DELETE',
        path: `${OVERRIDES}/{key}?org_id={org_id}`,
        needs: 'pricing:write',
        fields: [text('key', true), text('org_id', true)],
      }),
    ],
    catalog_versions_activate_rollback: [catalogList(true), refreshCatalog],
  },
  caching: {
    per_group_ttl_and_switch: setting(`${GROUPS}/{id}/cache-policy`, {
      value: 'cache_policy',
      version: 'version',
      needs: 'routing:write',
    }),
    hit_rate: report('/admin/v1/analytics/cache', { window: { days: 7, maxDays: 366, inclusive: true } }),
    flush_namespace: form('flush', {
      method: 'POST',
      path: '/admin/v1/cache/flush',
      needs: 'cache:write',
      fields: [text('namespace', true)],
    }),
    redis_status: [list('/admin/v1/cache/ping'), list('/admin/v1/cache/info')],
  },
  'api-reference': {
    admin_and_data_plane_documents: widget('api_reference'),
  },
  'transform-request': {
    preview_transformed_request_with_redacted_credentials: widget('transform_request'),
  },
};
