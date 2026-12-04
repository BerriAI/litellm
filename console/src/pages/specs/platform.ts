import type { PageSpec } from '../kit/types';
import { body, form, id, list, num, remove, report, row, setting, text, upload } from './helpers';
import { spend } from './usage';

const AGENTS = '/admin/v1/agents';
const SEARCH = '/admin/v1/search-tools';
const MEMORIES = '/admin/v1/memories';
const SKILLS = '/admin/v1/skills';
const PLUGINS = '/admin/v1/claude-code-plugins';

const RUNS = '/admin/v1/workflows/runs';

/** Platform feature pages: agents, memory, skills, workflows, search tools, hub, branding. The
 * telemetry, moyai and playground pages are components of their own (see `registry`). */
export const platformSpecs: Readonly<Record<string, PageSpec>> = {
  agents: {
    registry_crud: list(AGENTS, {
      create: { method: 'POST', path: AGENTS, needs: 'agents:write', fields: [body] },
      rowActions: [remove(`${AGENTS}/{id}`, 'agents:write')],
    }),
    agent_card_discovery: form('discover', { method: 'POST', path: `${AGENTS}/discover`, needs: 'agents:write', fields: [body] }),
    identity_providers: [
      report(`${AGENTS}/identity-providers`, { filters: ['org_id'] }),
      report(`${AGENTS}/{id}/identity`),
    ],
    kill_switch: form('kill_switch', {
      method: 'POST',
      path: `${AGENTS}/{id}/kill-switch`,
      needs: 'agents:write',
      fields: [id, body],
    }),
    make_public: form('make_public', {
      method: 'POST',
      path: `${AGENTS}/{id}/make-public`,
      needs: 'agents:make_public',
      fields: [id, body],
    }),
    agent_keys: [
      list('/admin/v1/keys?agent_id={id}', { columns: ['id', 'name', 'state', 'team_id', 'prefix', 'agent_id', 'expires_at', 'version'] }),
      form('create_agent_key', {
        method: 'POST',
        path: `${AGENTS}/{id}/keys`,
        needs: 'agents:write',
        secret: 'secret',
        fields: [id, text('name', true), text('team_id', true), { name: 'scopes', type: 'list', required: true }, text('project_id'), text('expires_at'), { name: 'owner', type: 'json' }],
      }),
    ],
    agent_spend: spend('/admin/v1/spend?scope_type=agent&scope_id={scope_id}'),
  },
  memory: {
    list_edit_delete_by_user_and_team: [
      list(MEMORIES, {
        columns: ['id', 'org_id', 'key', 'user_id', 'team_id', 'version'],
        filters: ['org_id', 'user_id', 'team_id'],
        rowActions: [remove(`${MEMORIES}/{id}`, 'memories:write')],
      }),
      form('save', {
        method: 'PUT',
        path: `${MEMORIES}/{id}`,
        ifMatchFrom: 'version',
        needs: 'memories:write',
        fields: [id, num('version', true), body],
      }),
    ],
  },
  skills: {
    plugin_marketplace_register_toggle_delete: list(PLUGINS, {
      columns: ['id', 'owner_org_id', 'name', 'plugin_version', 'enabled', 'version'],
      create: { method: 'POST', path: PLUGINS, needs: 'claude_code_plugins:write', fields: [body] },
      rowActions: [
        row('enable', 'POST', `${PLUGINS}/{id}/enable`, { ifMatchFrom: 'version', needs: 'claude_code_plugins:write' }),
        row('disable', 'POST', `${PLUGINS}/{id}/disable`, { ifMatchFrom: 'version', needs: 'claude_code_plugins:write' }),
        remove(`${PLUGINS}/{id}`, 'claude_code_plugins:write'),
      ],
    }),
    hosted_skills: [
      list(SKILLS, {
        columns: ['id', 'owner_org_id', 'name', 'visibility', 'version'],
        rowActions: [remove(`${SKILLS}/{id}`, 'skills:write')],
      }),
      form('set_visibility', {
        method: 'PUT',
        path: `${SKILLS}/{id}/visibility`,
        needs: 'skills:write',
        fields: [id, text('visibility', true)],
      }),
    ],
  },
  workflows: {
    runs_list_detail_events_messages: [
      list(RUNS, {
        idField: 'run_id',
        filters: ['workflow_type', 'status'],
        columns: ['run_id', 'workflow_type', 'status', 'created_by', 'team_id', 'created_at', 'updated_at'],
        detail: { path: `${RUNS}/{run_id}` },
      }),
      list(`${RUNS}/{id}/events`, {
        idField: 'event_id',
        columns: ['sequence_number', 'event_type', 'step_name', 'created_at'],
      }),
      list(`${RUNS}/{id}/messages`, {
        idField: 'message_id',
        columns: ['sequence_number', 'role', 'content', 'created_at'],
      }),
    ],
  },
  'search-tools': {
    crud: list(SEARCH, {
      create: { method: 'POST', path: SEARCH, needs: 'search_tools:write', fields: [body] },
      rowActions: [remove(`${SEARCH}/{id}`, 'search_tools:write')],
    }),
    providers_list: list(`${SEARCH}/providers`),
    connection_test: form('test', {
      method: 'POST',
      path: `${SEARCH}/{id}/test-connection`,
      needs: 'search_tools:test',
      fields: [id],
    }),
  },
  'model-hub-table': {
    visibility_toggles_for_groups_agents_servers: [
      setting('/admin/v1/hub-settings', { value: 'value', needs: 'settings:write' }),
      list('/admin/v1/model-groups', { columns: ['id', 'name', 'kind', 'visibility', 'owner_org_id', 'version'] }),
      form('set_visibility', {
        method: 'PUT',
        path: '/admin/v1/model-groups/{id}/visibility',
        etagFrom: '/admin/v1/model-groups/{id}',
        needs: 'models:write',
        fields: [id, text('visibility', true)],
      }),
    ],
    useful_links_and_intro: setting('/admin/v1/hub-settings', { value: 'value', needs: 'settings:write' }),
    claude_code_plugin_toggle: list(PLUGINS, {
      columns: ['id', 'name', 'enabled', 'version'],
      rowActions: [
        row('enable', 'POST', `${PLUGINS}/{id}/enable`, { ifMatchFrom: 'version', needs: 'claude_code_plugins:write' }),
        row('disable', 'POST', `${PLUGINS}/{id}/disable`, { ifMatchFrom: 'version', needs: 'claude_code_plugins:write' }),
      ],
    }),
  },
  'ui-theme': {
    theme_color_logo_favicon: [
      setting('/admin/v1/ui-settings', { value: 'value', needs: 'ui_settings:write', widens: 'ui_customization' }),
      upload('/admin/v1/ui-settings/logo', { needs: 'ui_settings:write', widens: 'ui_customization' }),
      upload('/admin/v1/ui-settings/favicon', { needs: 'ui_settings:write', widens: 'ui_customization' }),
    ],
  },
};
