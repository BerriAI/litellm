import type { PageSpec } from '../kit/types';
import type { Field } from '../kit/types';
import { body, form, id, integrationForm, json, list, names, num, remove, report, row, secretJson, setting, text, widget } from './helpers';

const INTEGRATIONS = '/admin/v1/integrations';
const GUARDRAILS = '/admin/v1/guardrails';
const POLICIES = '/admin/v1/policies';
const MCP = '/admin/v1/mcp-servers';
const OPENAPI_SPECS = '/admin/v1/mcp-openapi-specs';
const TOOLSETS = '/admin/v1/mcp-toolsets';

/** What defines an MCP server: its auth and static headers may hold credentials, so they are typed
 * into masked fields and sent once. */
const SERVER_FIELDS: readonly Field[] = [
  text('name', true),
  text('owner_org'),
  text('alias'),
  text('short_prefix'),
  text('transport', true),
  text('url'),
  text('protocol_version'),
  text('stdio_spec_id'),
  text('openapi_spec_id'),
  secretJson('auth', true),
  secretJson('static_headers'),
  names('forward_headers'),
  text('visibility'),
  text('network_exposure'),
  // Every server states its default per-call price; "0" is a free server (ruling 108).
  text('default_cost_per_query', true),
];

/** Integration, guardrail, policy, prompt, MCP and vector store pages. Request bodies whose shape
 * the gateway owns (provider kinds, policy documents) are one JSON field: the page never names a
 * field the gateway did not declare. */
export const integrationSpecs: Readonly<Record<string, PageSpec>> = {
  'logging-and-alerts': {
    callback_instances_crud_and_test: [
      integrationForm('integrations:write'),
      list(INTEGRATIONS, {
        rowActions: [
          row('test', 'POST', `${INTEGRATIONS}/{id}/test`, { needs: 'integrations:write' }),
          row('pause', 'POST', `${INTEGRATIONS}/{id}/pause`, { needs: 'integrations:write' }),
          row('resume', 'POST', `${INTEGRATIONS}/{id}/resume`, { needs: 'integrations:write' }),
          remove(`${INTEGRATIONS}/{id}`, 'integrations:write'),
        ],
      }),
    ],
    finops_exports: list('/admin/v1/exports', {
      idField: 'integration_id',
      rowActions: [row('run', 'POST', '/admin/v1/exports/{integration_id}/run', { needs: 'integrations:write' })],
    }),
    alert_type_routes: list('/admin/v1/alert-routes', {
      create: { method: 'POST', path: '/admin/v1/alert-routes', needs: 'alerts:write', fields: [body] },
      rowActions: [remove('/admin/v1/alert-routes/{id}', 'alerts:write')],
    }),
    alert_settings_thresholds_dedup_silence: [
      list('/admin/v1/alert-detectors', { idField: 'detector' }),
      form('save', {
        method: 'PATCH',
        path: '/admin/v1/alert-detectors/{name}',
        needs: 'alerts:write',
        fields: [text('name', true), { name: 'settings', type: 'json', required: true }, text('org_id')],
      }),
      list('/admin/v1/alert-silences', {
        create: { method: 'POST', path: '/admin/v1/alert-silences', needs: 'alerts:write', fields: [body] },
        rowActions: [remove('/admin/v1/alert-silences/{id}', 'alerts:write')],
      }),
    ],
    email_event_settings: [
      list('/admin/v1/email-event-settings', { idField: 'event', columns: ['event', 'enabled', 'template'] }),
      form('save', {
        method: 'PATCH',
        path: '/admin/v1/email-event-settings',
        needs: 'alerts:write',
        widens: 'email_branding',
        fields: [text('event', true), { name: 'enabled', type: 'bool' }, text('template'), text('org_id')],
      }),
      form('reset', {
        method: 'POST',
        path: '/admin/v1/email-event-settings/reset',
        needs: 'alerts:write',
        fields: [text('org_id')],
      }),
    ],
    ms_teams: list('/admin/v1/alert-channels', {
      create: { method: 'POST', path: '/admin/v1/alert-channels', needs: 'alerts:write', fields: [body] },
      rowActions: [remove('/admin/v1/alert-channels/{id}', 'alerts:write')],
    }),
    service_connectivity_test: form('test', {
      method: 'POST',
      path: '/admin/v1/alert-channels/{id}/test',
      needs: 'alerts:write',
      fields: [id],
    }),
  },
  guardrails: {
    instance_crud: list(GUARDRAILS, {
      create: { method: 'POST', path: GUARDRAILS, needs: 'guardrails:write', widens: 'scoped_guardrails', fields: [body] },
      rowActions: [remove(`${GUARDRAILS}/{id}`, 'guardrails:write')],
    }),
    provider_param_schema: list('/admin/v1/guardrail-drivers'),
    test_apply: form('test', { method: 'POST', path: `${GUARDRAILS}/test`, needs: 'guardrails:write', fields: [body] }),
    cel_rule_test: form('test', {
      method: 'POST',
      path: `${GUARDRAILS}/test`,
      needs: 'guardrails:write',
      fields: [json('draft', true), text('mode', true), names('texts')],
    }),
    blocked_words_validate: [
      list('/admin/v1/content-filter-lists'),
      form('validate', {
        method: 'POST',
        path: '/admin/v1/content-filter-lists/validate',
        needs: 'guardrails:write',
        fields: [body],
      }),
    ],
    submissions_approve_reject: list(GUARDRAILS, {
      rowActions: [
        row('approve', 'POST', `${GUARDRAILS}/{id}/approve`, { needs: 'guardrails:review' }),
        row('reject', 'POST', `${GUARDRAILS}/{id}/reject`, { confirm: true, needs: 'guardrails:review' }),
      ],
    }),
    realtime_test: form('test', {
      method: 'POST',
      path: `${GUARDRAILS}/test`,
      needs: 'guardrails:write',
      body: { mode: 'realtime_input_transcription' },
      fields: [json('draft', true), names('texts')],
    }),
  },
  policies: {
    policy_versions_draft_publish_archive: [
      list(POLICIES, {
        create: { method: 'POST', path: POLICIES, needs: 'policies:write', fields: [body] },
        rowActions: [remove(`${POLICIES}/{id}`, 'policies:write')],
      }),
      form('set_status', { method: 'PUT', path: `${POLICIES}/{id}/status`, needs: 'policies:write', fields: [id, body] }),
      list(`${POLICIES}/{policy_id}/versions`),
    ],
    attachments_and_impact_estimate: [
      list('/admin/v1/policy-attachments', {
        create: { method: 'POST', path: '/admin/v1/policy-attachments', needs: 'policy_attachments:write', fields: [body] },
        rowActions: [remove('/admin/v1/policy-attachments/{id}', 'policy_attachments:write')],
      }),
      form('estimate', {
        method: 'POST',
        path: '/admin/v1/policy-attachments/estimate-impact',
        needs: 'policy_attachments:read',
        fields: [body],
      }),
    ],
    resolve_and_pipeline_test: [
      form('resolve', { method: 'POST', path: `${POLICIES}/resolve`, needs: 'policies:read', fields: [body] }),
      form('test', { method: 'POST', path: `${POLICIES}/test-pipeline`, needs: 'policies:test', fields: [body] }),
    ],
    templates_enrich_suggest_test: [
      list('/admin/v1/policy-templates'),
      form('enrich', { method: 'POST', path: '/admin/v1/policy-templates/enrich', needs: 'policies:read', fields: [body] }),
      form('suggest', { method: 'POST', path: '/admin/v1/policy-templates/suggest', needs: 'policies:read', fields: [body] }),
      form('test', { method: 'POST', path: '/admin/v1/policy-templates/test', needs: 'policies:test', fields: [body] }),
    ],
  },
  prompts: {
    crud_versions_environments: [
      list('/admin/v1/prompts', {
        create: { method: 'POST', path: '/admin/v1/prompts', needs: 'prompts:write', fields: [body] },
        rowActions: [remove('/admin/v1/prompts/{id}', 'prompts:write')],
      }),
      list('/admin/v1/prompts/{prompt_id}/versions'),
    ],
    dotprompt_convert: form('convert', {
      method: 'POST',
      path: '/admin/v1/prompts/convert-dotprompt',
      needs: 'prompts:write',
      fields: [body],
    }),
    external_source_sync_status: list('/admin/v1/prompts/sync-status', {
      items: 'sources',
      idField: 'prompt_id',
      columns: ['name', 'source_kind', 'outcome', 'last_run_at', 'refs', 'failed_refs', 'error_summary', 'last_success_at'],
    }),
  },
  'mcp-servers': {
    server_crud_import_discover_openapi: [
      list(MCP, {
        columns: ['id', 'name', 'transport', 'url', 'visibility', 'network_exposure', 'approval_status', 'default_cost_per_query', 'price_unstated', 'owner_org', 'version'],
        filters: ['org_id'],
        create: { method: 'POST', path: MCP, needs: 'mcp_servers:write', fields: SERVER_FIELDS },
        rowActions: [remove(`${MCP}/{id}`, 'mcp_servers:write')],
      }),
      form('save', {
        method: 'PUT',
        path: `${MCP}/{id}`,
        etagFrom: `${MCP}/{id}`,
        needs: 'mcp_servers:write',
        fields: [id, ...SERVER_FIELDS],
      }),
      form('import', { method: 'POST', path: `${MCP}:import`, needs: 'mcp_servers:write', fields: [secretJson('servers', true)] }),
      list(OPENAPI_SPECS, {
        columns: ['id', 'name', 'owner_org', 'source_url', 'content_sha256', 'fetched_at', 'version'],
        filters: ['org_id'],
        create: {
          method: 'POST',
          path: OPENAPI_SPECS,
          needs: 'mcp_openapi_specs:write',
          fields: [text('name', true), text('owner_org'), text('url'), { name: 'content', type: 'json' }],
        },
        rowActions: [
          row('refresh', 'POST', `${OPENAPI_SPECS}/{id}/refresh`, {
            ifMatchFrom: 'version',
            needs: 'mcp_openapi_specs:write',
          }),
        ],
      }),
      list(`${OPENAPI_SPECS}/{spec_id}/tools`),
      list('/admin/v1/mcp-catalog/discover', { filters: ['query', 'category'] }),
      // The upstream authorization of a draft: its state is kept for the callback page to check.
      widget('mcp_draft_oauth'),
    ],
    health_status: list(`${MCP}/{server_id}/health`),
    submissions_and_toolsets: [
      form('submit', { method: 'POST', path: '/admin/v1/mcp-server-submissions', needs: 'mcp:submit', fields: SERVER_FIELDS }),
      list(MCP, {
        columns: ['id', 'name', 'owner_org', 'approval_status', 'version'],
        rowActions: [
          row('approve', 'POST', '/admin/v1/mcp-server-submissions/{id}/approve', { needs: 'mcp:review_submission' }),
          row('reject', 'POST', '/admin/v1/mcp-server-submissions/{id}/reject', {
            confirm: true,
            needs: 'mcp:review_submission',
          }),
        ],
      }),
      list(TOOLSETS, {
        filters: ['org_id'],
        create: {
          method: 'POST',
          path: TOOLSETS,
          needs: 'mcp_toolsets:write',
          fields: [text('name', true), text('owner_org'), json('tools')],
        },
        rowActions: [remove(`${TOOLSETS}/{id}`, 'mcp_toolsets:write')],
      }),
      form('replace_toolset', {
        method: 'PUT',
        path: `${TOOLSETS}/{id}`,
        etagFrom: `${TOOLSETS}/{id}`,
        needs: 'mcp_toolsets:write',
        fields: [id, json('tools', true)],
      }),
    ],
    sessions_list_terminate: list('/admin/v1/mcp-sessions?org_id={org_id}', {
      idField: 'session_id_prefix',
      columns: ['session_id_prefix', 'client_name', 'client_version', 'user_id', 'team_id', 'client_ip', 'idle_seconds', 'in_flight'],
      rowActions: [
        row('terminate', 'DELETE', '/admin/v1/mcp-sessions?org_id={org_id}&session_id_prefix={session_id_prefix}', {
          confirm: true,
          needs: 'mcp:terminate_session',
        }),
      ],
    }),
    user_credentials_and_variables: list(`${MCP}/{server_id}/user-credentials`, {
      idField: 'user_id',
      columns: ['user_id', 'org_id', 'kind', 'expires_at', 'scopes', 'updated_at'],
      rowActions: [
        row('revoke', 'DELETE', `${MCP}/{server_id}/user-credentials/{user_id}`, {
          confirm: true,
          needs: 'mcp:revoke_user_credential',
        }),
      ],
    }),
    semantic_filter_and_tool_search_settings: setting('/admin/v1/mcp-settings/semantic-filter', {
      value: 'settings',
      version: 'version',
      needs: 'mcp_settings:write',
    }),
    // The tools a saved server lists, and the test of a server before it is saved. Calling a
    // tool is a data plane request with a key (`/mcp-rest/tools/call`), not a management route.
    tool_test_list_call: [
      list(`${MCP}/{server_id}/tools`),
      form('test_list_tools', { method: 'POST', path: `${MCP}:test-list-tools`, needs: 'mcp_servers:test', fields: [text('server_id', true)] }),
    ],
    gateway_egress_ip: report('/admin/v1/system/egress-ips'),
    make_public: form('make_public', {
      method: 'PATCH',
      path: `${MCP}/{id}`,
      etagFrom: `${MCP}/{id}`,
      needs: 'mcp:make_public',
      fields: [id, { name: 'public_listing', type: 'bool' }],
    }),
  },
  'vector-stores': {
    // Managed stores only: registering an external index and editing a store have no route (design 8.11.7).
    register_create_edit_delete: list('/admin/v1/vector-stores', {
      columns: ['id', 'name', 'state', 'org_id', 'team_id', 'owner_user_id', 'owner_service_account_id', 'bytes', 'created_at', 'expires_at'],
      rowActions: [remove('/admin/v1/vector-stores/{id}', 'vector_stores:write')],
    }),
    rag_ingest: form('ingest', {
      method: 'POST',
      path: '/admin/v1/vector-stores/{id}/ingest',
      needs: 'vector_stores:write',
      fields: [id, json('file'), text('file_url'), text('file_id'), text('ocr_model'), json('chunking_strategy')],
    }),
    retrieval_test: form('search', {
      method: 'POST',
      path: '/admin/v1/vector-stores/{id}/search',
      needs: 'vector_stores:write',
      fields: [id, text('query', true), num('max_num_results')],
    }),
    credentials_selector: list('/admin/v1/credentials', { columns: ['id', 'name', 'kind', 'owner_org_id', 'allowed_provider'] }),
  },
};
