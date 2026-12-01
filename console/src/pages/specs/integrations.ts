import type { PageSpec } from '../kit/types';
import { body, form, id, integrationForm, list, remove, row, setting, text, unavailable } from './helpers';

const INTEGRATIONS = '/admin/v1/integrations';
const GUARDRAILS = '/admin/v1/guardrails';
const POLICIES = '/admin/v1/policies';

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
    test_apply: form('test', { method: 'POST', path: `${GUARDRAILS}/test`, needs: 'guardrails:test', fields: [body] }),
    cel_rule_test: unavailable('CEL rule test endpoint'),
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
    realtime_test: unavailable('realtime guardrail test endpoint'),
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
    external_source_sync_status: unavailable('/admin/v1/prompts/sync-status'),
  },
  'mcp-servers': {
    server_crud_import_discover_openapi: unavailable('/admin/v1/mcp-servers', '/admin/v1/mcp-openapi-specs'),
    health_status: unavailable('/admin/v1/mcp-servers/{id}/health'),
    submissions_and_toolsets: unavailable('/admin/v1/mcp-submissions', '/admin/v1/mcp-toolsets'),
    sessions_list_terminate: unavailable('/admin/v1/mcp-sessions'),
    user_credentials_and_variables: unavailable('/admin/v1/mcp-servers/{id}/user-credentials'),
    semantic_filter_and_tool_search_settings: setting('/admin/v1/mcp-settings/semantic-filter', {
      value: 'settings',
      version: 'version',
      needs: 'mcp_settings:write',
    }),
    tool_test_list_call: unavailable('/admin/v1/mcp-servers/{id}/tools'),
    gateway_egress_ip: unavailable('/admin/v1/mcp-servers/egress-ip'),
    make_public: unavailable('/admin/v1/mcp-servers/{id}/make-public'),
  },
  'vector-stores': {
    register_create_edit_delete: unavailable('/admin/v1/vector-stores'),
    rag_ingest: unavailable('/admin/v1/vector-stores/{id}/ingest'),
    retrieval_test: unavailable('/admin/v1/vector-stores/{id}/search'),
    credentials_selector: unavailable('/admin/v1/credentials?kind=vector_store'),
  },
};
