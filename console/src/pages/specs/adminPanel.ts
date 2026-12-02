import type { PageSpec } from '../kit/types';
import { body, form, list, remove, row, setting, text, widget } from './helpers';

const IDP = '/admin/v1/identity-providers';
const AUTH = '/admin/v1/platform-settings/auth';
const UI_PLUGINS = '/admin/v1/ui-plugins';

/** The admin panel's tabs, one section per function. */
export const adminPanelSpecs: Readonly<Record<string, PageSpec>> = {
  'admin-panel': {
    idp_crud_and_test: list(IDP, {
      create: { method: 'POST', path: IDP, needs: 'identity_providers:write', widens: 'org_idp', fields: [body] },
      rowActions: [
        row('test', 'POST', `${IDP}/{id}/test`, { needs: 'identity_providers:write' }),
        remove(`${IDP}/{id}`, 'identity_providers:write'),
      ],
    }),
    group_to_role_mapping: list(`${IDP}/{idp_id}/role-mappings`, {
      create: {
        method: 'POST',
        path: `${IDP}/{idp_id}/role-mappings`,
        needs: 'role_mappings:write',
        fields: [body],
      },
      rowActions: [remove(`${IDP}/{idp_id}/role-mappings/{id}`, 'role_mappings:write')],
    }),
    org_email_domains: list('/admin/v1/org-email-domains', {
      create: { method: 'POST', path: '/admin/v1/org-email-domains', needs: 'email_domains:write', fields: [body] },
      rowActions: [
        row('verify', 'POST', '/admin/v1/org-email-domains/{id}/verify', { needs: 'email_domains:write' }),
        row('approve', 'POST', '/admin/v1/org-email-domains/{id}/approve', { needs: 'email_domains:approve' }),
        row('revoke', 'POST', '/admin/v1/org-email-domains/{id}/revoke', { confirm: true, needs: 'email_domains:write' }),
      ],
    }),
    platform_ip_allowlist_with_lockout_confirmation: setting(AUTH, {
      method: 'PATCH',
      value: 'settings',
      version: 'version',
      confirmLockout: true,
      needs: 'auth_settings:write',
      widens: 'scoped_ip_allowlist',
    }),
    login_throttle_and_password_policy: setting(AUTH, { method: 'PATCH', value: 'settings', version: 'version', needs: 'auth_settings:write' }),
    session_limits: setting(AUTH, { method: 'PATCH', value: 'settings', version: 'version', needs: 'auth_settings:write' }),
    scim_tokens_shown_once: list(`${IDP}/{idp_id}/scim-tokens`, {
      create: {
        method: 'POST',
        path: `${IDP}/{idp_id}/scim-tokens`,
        needs: 'scim_tokens:write',
        widens: 'scim',
        secret: 'token',
        fields: [body],
      },
      rowActions: [
        row('rotate', 'POST', `${IDP}/{idp_id}/scim-tokens/{id}/rotate`, {
          secret: 'token',
          confirm: true,
          needs: 'scim_tokens:write',
        }),
        remove(`${IDP}/{idp_id}/scim-tokens/{id}`, 'scim_tokens:write'),
      ],
    }),
    scim_guard_approve_reset: [
      list(`${IDP}/{idp_id}/scim-guard`),
      form('approve', {
        method: 'POST',
        path: `${IDP}/{idp_id}/scim-guard/approve`,
        needs: 'scim_guard:approve',
        fields: [text('idp_id', true)],
      }),
      form('reset', {
        method: 'POST',
        path: `${IDP}/{idp_id}/scim-guard/reset`,
        needs: 'scim_guard:approve',
        fields: [text('idp_id', true)],
      }),
    ],
    nav_visibility_and_page_access: setting('/admin/v1/ui-settings', { value: 'value',
      needs: 'ui_settings:write',
      widens: 'ui_customization',
    }),
    user_banner: setting('/admin/v1/ui-settings', { value: 'value', needs: 'ui_settings:write', widens: 'ui_customization' }),
    default_language: setting('/admin/v1/ui-settings', { value: 'value', needs: 'ui_settings:write', widens: 'ui_customization' }),
    body_mode_retention_redaction: setting('/admin/v1/settings/request-logging', { value: 'value', needs: 'settings:write' }),
    org_and_team_overrides_only_tighten: [
      setting('/admin/v1/orgs/{org_id}/logging-policy', { value: 'policy', needs: 'settings:write' }),
      setting('/admin/v1/teams/{team_id}/logging-policy', { value: 'policy', needs: 'settings:write' }),
    ],
    read_only_status_and_test: [
      list('/admin/v1/system/secret-backends', { idField: 'name', columns: ['name', 'configured', 'reachable', 'latency_ms'] }),
      form('test', { method: 'POST', path: '/admin/v1/system/secret-backends:test', needs: 'system:write' }),
    ],
    plugin_list_and_enable: [
      list(UI_PLUGINS, {
        columns: ['id', 'name', 'display_name', 'url', 'enabled', 'version'],
        create: {
          method: 'POST',
          path: UI_PLUGINS,
          needs: 'ui_plugins:write',
          fields: [text('name', true), text('display_name'), text('url', true), text('credential_id')],
        },
        rowActions: [
          row('enable', 'PATCH', `${UI_PLUGINS}/{id}`, { body: { enabled: true }, ifMatchFrom: 'version', needs: 'ui_plugins:write' }),
          row('disable', 'PATCH', `${UI_PLUGINS}/{id}`, { body: { enabled: false }, ifMatchFrom: 'version', needs: 'ui_plugins:write' }),
          remove(`${UI_PLUGINS}/{id}`, 'ui_plugins:write'),
        ],
      }),
      widget('ui_plugins'),
    ],
    settings_read_write: setting('/admin/v1/settings/websearch-interception', { value: 'value', needs: 'settings:write' }),
  },
};
