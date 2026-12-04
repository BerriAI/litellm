import type { PageSpec } from '../kit/types';
import { body, form, id, json, list, names, note, num, remove, report, row, setting, text, unavailable } from './helpers';
import { DAYS, spend } from './usage';

const KEYS = '/admin/v1/keys';
const ACCESS_GROUPS = '/admin/v1/access-groups';
const GRANTS = '/admin/v1/grants';
const TEMPLATES = '/admin/v1/limit-policy-templates';
const ORGS = '/admin/v1/organizations';
const PROJECTS = '/admin/v1/projects';
const TAGS = '/admin/v1/tags';
const TEAMS = '/admin/v1/teams';
const USERS = '/admin/v1/users';
const DEFAULTS = '/admin/v1/tenant-defaults';

/** Identity and tenancy pages. Routes the gateway has: keys, budget balances and adjustments,
 * teams (list, joinable, join), invitations. The rest of the resources have no management route
 * yet and say so. */
export const tenancySpecs: Readonly<Record<string, PageSpec>> = {
  'api-keys': {
    list_filter_search: list(KEYS, {
      columns: ['id', 'name', 'state', 'team_id', 'prefix', 'expires_at', 'version'],
      filters: ['q', 'state', 'project_id'],
    }),
    create_incl_service_account_and_agent_key: form('create', {
      method: 'POST',
      path: KEYS,
      needs: 'keys:write',
      secret: 'secret',
      fields: [
        { name: 'name', required: true },
        { name: 'team_id', required: true },
        { name: 'scopes', type: 'list', required: true },
        names('allowed_models'),
        names('allowed_tags'),
        names('default_tags'),
        names('policies'),
        names('allowed_prompts'),
        names('allowed_search_tools'),
        text('project_id'),
        text('expires_at'),
        { name: 'owner', type: 'json' },
      ],
    }),
    edit_models_tags_limits_object_permissions: form('save', {
      method: 'PATCH',
      path: `${KEYS}/{id}`,
      etagFrom: `${KEYS}/{id}`,
      needs: 'keys:write',
      fields: [
        id,
        text('name'),
        names('allowed_models'),
        names('allowed_tags'),
        names('default_tags'),
        names('policies'),
        names('allowed_prompts'),
        names('allowed_search_tools'),
      ],
    }),
    rotate_claim_block_unblock_revoke: list(KEYS, {
      columns: ['id', 'name', 'state', 'owner_user_id'],
      rowActions: [
        row('rotate', 'POST', `${KEYS}/{id}/rotate`, { secret: 'secret', confirm: true, needs: 'keys:rotate' }),
        row('claim', 'POST', `${KEYS}/{id}/claim`, { secret: 'secret', confirm: true, needs: 'keys:claim' }),
        row('block', 'POST', `${KEYS}/{id}/block`, { needs: 'keys:write' }),
        row('unblock', 'POST', `${KEYS}/{id}/unblock`, { needs: 'keys:write' }),
        row('revoke', 'POST', `${KEYS}/{id}/revoke`, { confirm: true, needs: 'keys:write' }),
      ],
    }),
    bulk_update: form('bulk_update', {
      method: 'POST',
      path: `${KEYS}/bulk-update`,
      needs: 'keys:write',
      fields: [{ name: 'items', type: 'json', required: true }],
    }),
    period_spend: list('/admin/v1/budget-balances?scope_type={scope_type}&scope_id={scope_id}'),
    reset_spend_via_adjustment: form('adjust', {
      method: 'POST',
      path: '/admin/v1/budget-adjustments',
      needs: 'billing:adjust',
      fields: [
        text('scope_type', true),
        text('scope_id', true),
        text('period', true),
        text('amount', true),
        text('reason', true),
      ],
    }),
  },
  'access-groups': {
    crud: [
      list(ACCESS_GROUPS, {
        columns: ['id', 'name', 'owner_org_id', 'description', 'version'],
        create: {
          method: 'POST',
          path: ACCESS_GROUPS,
          needs: 'access_groups:write',
          fields: [text('name', true), text('owner_org_id'), text('description')],
        },
        rowActions: [remove(`${ACCESS_GROUPS}/{id}`, 'access_groups:write')],
      }),
      form('save', {
        method: 'PATCH',
        path: `${ACCESS_GROUPS}/{id}`,
        etagFrom: `${ACCESS_GROUPS}/{id}`,
        needs: 'access_groups:write',
        fields: [id, text('name'), text('description')],
      }),
    ],
    // An access group holds model groups, and a grant gives a model group to an organization,
    // team or project; there is no grant to a key.
    grant_to_org_team_key: [
      form('set_members', {
        method: 'PUT',
        path: `${ACCESS_GROUPS}/{id}/members`,
        etagFrom: `${ACCESS_GROUPS}/{id}`,
        needs: 'access_groups:write',
        fields: [id, names('model_group_ids'), names('mcp_server_ids')],
      }),
      list(GRANTS, {
        columns: ['id', 'resource_kind', 'resource_id', 'grantee', 'created_by_user_id'],
        filters: ['grantee_org_id', 'grantee_team_id', 'grantee_project_id', 'resource_kind'],
        create: {
          method: 'POST',
          path: GRANTS,
          needs: 'grants:write',
          fields: [text('model_group_id', true), text('grantee_kind', true), text('grantee_id', true)],
        },
        rowActions: [remove(`${GRANTS}/{id}`, 'grants:write')],
      }),
    ],
    // Read only: an access group holds no limit of its own. The budgets set on a scope for access
    // groups are its balance rows of resource kind access_group (the group is the resource_id).
    group_budget: report('/admin/v1/budget-balances?scope_type={scope_type}&scope_id={scope_id}&resource_kind=access_group'),
  },
  budgets: {
    template_crud: [
      list(TEMPLATES, {
        columns: ['id', 'name', 'owner_org_id', 'policy', 'version'],
        create: {
          method: 'POST',
          path: TEMPLATES,
          needs: 'limits:write',
          fields: [text('name', true), text('owner_org_id'), json('policy', true)],
        },
        rowActions: [remove(`${TEMPLATES}/{id}`, 'limits:write')],
      }),
      form('save', {
        method: 'PATCH',
        path: `${TEMPLATES}/{id}`,
        etagFrom: `${TEMPLATES}/{id}`,
        needs: 'limits:write',
        fields: [id, text('name'), json('policy')],
      }),
    ],
    // A template edit reaches every referrer; the report names them (teams, keys, end users) as far
    // as the reader's scope sees them.
    referrers_update_together: report(`${TEMPLATES}/{id}/referrers`),
  },
  organizations: {
    crud: list(ORGS, {
      columns: ['id', 'name', 'allowed_models', 'end_user_auto_create', 'end_user_cap', 'version'],
      create: { method: 'POST', path: ORGS, needs: 'organizations:write', fields: [text('name', true)] },
      rowActions: [remove(`${ORGS}/{id}`, 'organizations:write')],
    }),
    members_add_remove_role: [
      list(`${ORGS}/{org_id}/members`, {
        columns: ['id', 'user_id', 'org_id', 'role', 'version'],
        create: {
          method: 'POST',
          path: `${ORGS}/{org_id}/members`,
          needs: 'memberships:write',
          fields: [text('user_id', true), text('role', true)],
        },
        rowActions: [remove(`${ORGS}/{org_id}/members/{id}`, 'memberships:write')],
      }),
      form('set_role', {
        method: 'PATCH',
        path: `${ORGS}/{org_id}/members/{membership_id}`,
        ifMatchFrom: 'version',
        needs: 'memberships:write',
        fields: [text('org_id', true), text('membership_id', true), num('version', true), text('role', true)],
      }),
    ],
    models_limits_object_permissions: [
      form('save', {
        method: 'PATCH',
        path: `${ORGS}/{id}`,
        etagFrom: `${ORGS}/{id}`,
        needs: 'organizations:write',
        fields: [id, text('name'), names('allowed_models'), num('end_user_cap')],
      }),
      form('set_limit_policy', {
        method: 'PUT',
        path: `${ORGS}/{id}/limit-policy`,
        etagFrom: `${ORGS}/{id}`,
        needs: 'limits:write',
        fields: [id, json('policy', true)],
      }),
    ],
    teams_under_org: list(`${TEAMS}?org_id={org_id}`, {
      columns: ['id', 'name', 'org_id', 'blocked', 'version'],
    }),
  },
  projects: {
    crud: [
      list(PROJECTS, {
        columns: ['id', 'org_id', 'team_id', 'name', 'allowed_models', 'priority_class', 'version'],
        create: {
          method: 'POST',
          path: PROJECTS,
          needs: 'projects:write',
          fields: [text('team_id', true), text('name', true)],
        },
        rowActions: [remove(`${PROJECTS}/{id}`, 'projects:write')],
      }),
      form('save', {
        method: 'PATCH',
        path: `${PROJECTS}/{id}`,
        etagFrom: `${PROJECTS}/{id}`,
        needs: 'projects:write',
        fields: [
          id,
          text('name'),
          names('allowed_models'),
          text('priority_class'),
          names('policies'),
          names('allowed_prompts'),
          names('allowed_plugins'),
          names('allowed_search_tools'),
          names('allowed_harnesses'),
        ],
      }),
      form('set_limit_policy', {
        method: 'PUT',
        path: `${PROJECTS}/{id}/limit-policy`,
        etagFrom: `${PROJECTS}/{id}`,
        needs: 'limits:write',
        fields: [id, json('policy', true)],
      }),
    ],
    project_keys: list(`${KEYS}?project_id={project_id}`, {
      columns: ['id', 'name', 'state', 'project_id'],
    }),
    model_quota: note('projects.model_quota_note'),
  },
  'tag-management': {
    crud: [
      list(TAGS, {
        columns: ['id', 'org_id', 'name', 'version'],
        filters: ['org_id'],
        create: {
          method: 'POST',
          path: TAGS,
          needs: 'tags:write',
          fields: [text('org_id', true), text('name', true), json('policy')],
        },
        rowActions: [remove(`${TAGS}/{id}`, 'tags:write')],
      }),
      form('save', {
        method: 'PATCH',
        path: `${TAGS}/{id}`,
        etagFrom: `${TAGS}/{id}`,
        needs: 'tags:write',
        fields: [id, text('name', true)],
      }),
    ],
    // The usage rollups by tag: requests, tokens and spend per UTC day and tag.
    tag_usage: report('/admin/v1/analytics/tags', { window: DAYS }),
  },
  teams: {
    crud: [
      list(TEAMS, {
        columns: ['id', 'name', 'org_id', 'blocked', 'version'],
        filters: ['q'],
        create: {
          method: 'POST',
          path: TEAMS,
          needs: 'teams:write',
          fields: [text('org_id', true), text('name', true), json('limit_policy'), names('allowed_models')],
        },
        rowActions: [
          row('block', 'POST', `${TEAMS}/{id}/block`, { ifMatchFrom: 'version', needs: 'teams:write' }),
          row('unblock', 'POST', `${TEAMS}/{id}/unblock`, { ifMatchFrom: 'version', needs: 'teams:write' }),
          remove(`${TEAMS}/{id}`, 'teams:write'),
          row('delete_revoke_keys', 'DELETE', `${TEAMS}/{id}?cascade=revoke`, { confirm: true, needs: 'teams:write' }),
        ],
      }),
      form('save', {
        method: 'PATCH',
        path: `${TEAMS}/{id}`,
        etagFrom: `${TEAMS}/{id}`,
        needs: 'teams:write',
        fields: [
          id,
          text('name'),
          names('allowed_tags'),
          names('default_tags'),
          names('policies'),
          names('allowed_prompts'),
          names('allowed_plugins'),
          names('allowed_search_tools'),
          names('allowed_harnesses'),
        ],
      }),
      form('set_limit_policy', {
        method: 'PUT',
        path: `${TEAMS}/{id}/limit-policy`,
        etagFrom: `${TEAMS}/{id}`,
        needs: 'limits:write',
        fields: [id, json('policy', true)],
      }),
    ],
    members_incl_bulk: [
      list(`${TEAMS}/{team_id}/members`, {
        columns: ['id', 'user_id', 'org_id', 'team_id', 'role', 'version'],
        create: {
          method: 'POST',
          path: `${TEAMS}/{team_id}/members`,
          needs: 'memberships:write',
          fields: [text('user_id', true), text('role', true)],
        },
        rowActions: [remove(`${TEAMS}/{team_id}/members/{id}`, 'memberships:write')],
      }),
      form('set_role', {
        method: 'PATCH',
        path: `${TEAMS}/{team_id}/members/{membership_id}`,
        ifMatchFrom: 'version',
        needs: 'memberships:write',
        fields: [text('team_id', true), text('membership_id', true), num('version', true), text('role', true)],
      }),
      form('bulk_add', {
        method: 'POST',
        path: `${TEAMS}/{team_id}/members/bulk`,
        needs: 'memberships:write',
        fields: [text('team_id', true), json('members', true)],
      }),
    ],
    member_permissions_read_only: list(`${TEAMS}/{team_id}/member-permissions`),
    member_budget_adjustment: form('adjust', {
      method: 'POST',
      path: '/admin/v1/budget-adjustments',
      needs: 'billing:adjust',
      fields: [
        text('scope_type', true),
        text('scope_id', true),
        text('period', true),
        text('amount', true),
        text('reason', true),
      ],
    }),
    models_and_aliases: form('save', {
      method: 'PATCH',
      path: `${TEAMS}/{id}`,
      etagFrom: `${TEAMS}/{id}`,
      needs: 'teams:write',
      fields: [id, names('allowed_models'), json('model_aliases')],
    }),
    // A team's callbacks are its logging policy: the destinations and body mode of its own logs.
    team_callbacks: setting(`${TEAMS}/{team_id}/logging-policy`, { value: 'policy', needs: 'settings:write' }),
    default_team_settings: setting(`${DEFAULTS}/team`, { value: 'value', needs: 'settings:write' }),
    joinable_teams: list('/admin/v1/teams?joinable=true', {
      columns: ['id', 'name', 'org_id'],
      rowActions: [row('join', 'POST', '/admin/v1/teams/{id}/join')],
    }),
    team_keys: list(`${KEYS}?team_id={team_id}`, {
      columns: ['id', 'name', 'state', 'team_id'],
    }),
    spend_by_member: spend(`/admin/v1/spend?scope_type=team&scope_id={team_id}&group_by=user`),
    deleted_teams_view: list('/admin/v1/teams?state=deleted', {
      columns: ['id', 'name', 'org_id', 'deleted'],
    }),
  },
  users: {
    crud: [
      list(USERS, {
        columns: ['id', 'email', 'status', 'platform_role', 'display_name', 'version'],
        filters: ['q', 'role', 'org_id'],
        create: { method: 'POST', path: USERS, needs: 'users:write', fields: [text('email', true), text('platform_role')] },
        rowActions: [
          row('block', 'POST', `${USERS}/{id}/block`, { confirm: true, needs: 'users:write' }),
          row('unblock', 'POST', `${USERS}/{id}/unblock`, { needs: 'users:write' }),
          remove(`${USERS}/{id}`, 'users:write'),
        ],
      }),
      form('save', {
        method: 'PATCH',
        path: `${USERS}/{id}`,
        etagFrom: `${USERS}/{id}`,
        needs: 'users:write',
        fields: [id, text('email'), text('display_name'), text('platform_role')],
      }),
    ],
    bulk_create_and_update: [
      form('bulk_create', {
        method: 'POST',
        path: `${USERS}/bulk-create`,
        needs: 'users:write',
        fields: [json('items', true)],
      }),
      form('bulk_update', {
        method: 'POST',
        path: `${USERS}/bulk-update`,
        needs: 'users:write',
        fields: [json('items', true)],
      }),
    ],
    roles: list('/admin/v1/meta/roles', { items: 'roles', idField: 'name', columns: ['name', 'permissions'] }),
    invite_and_resend: list('/admin/v1/invitations', {
      create: { method: 'POST', path: '/admin/v1/invitations', needs: 'invitations:write', fields: [body] },
      rowActions: [
        row('resend', 'POST', '/admin/v1/invitations/{id}/resend', { needs: 'invitations:write' }),
        row('delete', 'DELETE', '/admin/v1/invitations/{id}', { confirm: true, needs: 'invitations:write' }),
      ],
    }),
    default_user_settings: setting(`${DEFAULTS}/user`, { value: 'value', needs: 'settings:write' }),
    user_detail: list(`${USERS}/{user_id}`),
    // The user cap of the license, read from the entitlements: a create refused for it says so.
    max_users_limit_message: list('/admin/v1/license/entitlements'),
  },
};
