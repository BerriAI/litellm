import type { PageSpec } from '../kit/types';
import { body, form, id, list, names, row, text, unavailable } from './helpers';

const KEYS = '/admin/v1/keys';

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
    crud: unavailable('/admin/v1/access-groups'),
    grant_to_org_team_key: unavailable('/admin/v1/access-groups/{id}/grants'),
    group_budget: unavailable('/admin/v1/access-groups/{id}/budget'),
  },
  budgets: {
    template_crud: unavailable('/admin/v1/budgets'),
    referrers_update_together: unavailable('/admin/v1/budgets/{id}/referrers'),
  },
  organizations: {
    crud: unavailable('/admin/v1/organizations'),
    members_add_remove_role: unavailable('/admin/v1/organizations/{id}/members'),
    models_limits_object_permissions: unavailable('/admin/v1/organizations/{id}'),
    teams_under_org: unavailable('/admin/v1/organizations/{id}/teams'),
  },
  projects: {
    crud: unavailable('/admin/v1/projects'),
    project_keys: list(`${KEYS}?project_id={project_id}`, {
      columns: ['id', 'name', 'state', 'project_id'],
    }),
    model_quota: unavailable('/admin/v1/projects/{id}/model-quota'),
  },
  'tag-management': {
    crud: unavailable('/admin/v1/tags'),
    tag_usage: unavailable('/admin/v1/tags/{name}/usage'),
  },
  teams: {
    crud: [
      list('/admin/v1/teams', { columns: ['id', 'name', 'org_id', 'blocked', 'version'] }),
      unavailable('/admin/v1/teams (create)', '/admin/v1/teams/{id} (update, delete)'),
    ],
    members_incl_bulk: unavailable('/admin/v1/teams/{id}/members'),
    member_permissions_read_only: unavailable('/admin/v1/teams/{id}/members/{user_id}/permissions'),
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
    models_and_aliases: unavailable('/admin/v1/teams/{id}'),
    team_callbacks: unavailable('/admin/v1/teams/{id}/callbacks'),
    default_team_settings: unavailable('/admin/v1/settings/team-defaults'),
    joinable_teams: list('/admin/v1/teams?joinable=true', {
      columns: ['id', 'name', 'org_id'],
      rowActions: [row('join', 'POST', '/admin/v1/teams/{id}/join')],
    }),
    team_keys: unavailable('/admin/v1/keys?team_id='),
    spend_by_member: unavailable('/admin/v1/spend?group_by=member'),
    deleted_teams_view: list('/admin/v1/teams?state=deleted', {
      columns: ['id', 'name', 'org_id', 'deleted'],
    }),
  },
  users: {
    crud: unavailable('/admin/v1/users'),
    bulk_create_and_update: unavailable('/admin/v1/users/bulk'),
    roles: unavailable('/admin/v1/meta/roles'),
    invite_and_resend: list('/admin/v1/invitations', {
      create: { method: 'POST', path: '/admin/v1/invitations', needs: 'invitations:write', fields: [body] },
      rowActions: [row('delete', 'DELETE', '/admin/v1/invitations/{id}', { confirm: true, needs: 'invitations:write' })],
    }),
    default_user_settings: unavailable('/admin/v1/settings/user-defaults'),
    user_detail: unavailable('/admin/v1/users/{id}'),
    max_users_limit_message: unavailable('/admin/v1/license/entitlements (max_users)'),
  },
};
