import { cleanup, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { afterEach, beforeEach, describe, expect, it } from 'vitest';

import { request, runtime } from '../api/request';
import { clearBrowserCookies } from '../test/gateway';
import { strictI18n } from '../test/harness';
import { definePageCases, openAs, say, sectionOf } from '../test/pages';
import { specs } from './registry';
import { panelsOf } from './kit/types';

beforeEach(async () => {
  await strictI18n();
});

afterEach(() => {
  cleanup();
  clearBrowserCookies();
});

const PAGES = [
  'api-keys',
  'access-groups',
  'budgets',
  'organizations',
  'projects',
  'tag-management',
  'teams',
  'users',
] as const;

async function createKey(teamId: string, name: string): Promise<string> {
  const reply = await request<{ key_id: string }>('POST', '/admin/v1/keys', {
    body: { team_id: teamId, name, scopes: ['inference'] },
    idempotencyKey: crypto.randomUUID(),
  });
  return reply.data.key_id;
}

describe('tenancy', () => {
  for (const id of PAGES) describe(id, () => definePageCases(id));

  it('pages_tenancy::keys_page_shows_the_secret_once_and_never_after_reload', async () => {
    // A key's owner must be a member of its team: the key is created by an organization administrator
    // who is one, not by the platform administrator, who holds no membership.
    const { gateway } = await openAs('org_admin', 'api-keys');
    const section = await sectionOf('api-keys', 'create_incl_service_account_and_agent_key');
    const user = userEvent.setup();
    await user.type(within(section).getByLabelText(say('fields.name')), 'console-secret-once');
    await user.type(within(section).getByLabelText(say('fields.team_id')), gateway.org_admin.team_id);
    await user.type(within(section).getByLabelText(say('fields.scopes')), 'inference');
    await user.click(within(section).getByRole('button', { name: say('actions.create') }));
    const notice = await within(section).findByRole('status', { name: say('kit.secretTitle') });
    const secret = within(notice).getByText(/\S+/, { selector: 'code' }).textContent ?? '';
    expect(secret.length).toBeGreaterThan(8);
    await user.click(within(notice).getByRole('button', { name: say('kit.secretDone') }));
    expect(document.body.textContent).not.toContain(secret);
    // After a reload of the page the secret is nowhere, in the list or in a key read by id.
    cleanup();
    await openAs('org_admin', 'api-keys');
    await sectionOf('api-keys', 'list_filter_search');
    await waitFor(() => expect(screen.queryAllByText('console-secret-once').length).toBeGreaterThan(0));
    expect(document.body.textContent).not.toContain(secret);
    const listed = await request<{ items: { id: string; name: string | null }[] }>('GET', '/admin/v1/keys?q=console-secret-once');
    const key = listed.data.items.find((item) => item.name === 'console-secret-once');
    const read = await request<Record<string, unknown>>('GET', `/admin/v1/keys/${key?.id ?? ''}`);
    expect(JSON.stringify(read.data)).not.toContain(secret);
  });

  it('pages_tenancy::rotate_shows_the_new_secret_once', async () => {
    const { gateway } = await openAs('org_admin', 'api-keys');
    const keyId = await createKey(gateway.org_admin.team_id, 'console-rotate');
    cleanup();
    await openAs('org_admin', 'api-keys');
    const section = await sectionOf('api-keys', 'rotate_claim_block_unblock_revoke');
    const user = userEvent.setup();
    await user.click(await within(section).findByRole('button', { name: `${say('actions.rotate')} ${keyId}` }));
    await user.click(screen.getByRole('button', { name: say('dialog.confirm') }));
    const notice = await within(section).findByRole('status', { name: say('kit.secretTitle') });
    const secret = within(notice).getByText(/\S+/, { selector: 'code' }).textContent ?? '';
    expect(secret.length).toBeGreaterThan(8);
    await user.click(within(notice).getByRole('button', { name: say('kit.secretDone') }));
    expect(document.body.textContent).not.toContain(secret);
  });

  it('pages_tenancy::org_admin_does_not_see_other_orgs_in_any_selector', async () => {
    const { gateway } = await openAs('org_admin', 'teams');
    const section = await sectionOf('teams', 'crud');
    await waitFor(() => expect(within(section).queryAllByRole('table').length).toBeGreaterThan(0));
    const table = within(section).getByRole('table');
    const columns = within(table).getAllByRole('columnheader').map((header) => header.textContent);
    const at = columns.indexOf('org_id');
    expect(at).toBeGreaterThanOrEqual(0);
    const cells = within(table)
      .getAllByRole('row')
      .slice(1)
      .map((row) => within(row).getAllByRole('cell')[at]?.textContent);
    for (const cell of cells) {
      if (cell !== say('table.empty')) expect(cell).toBe(gateway.org_admin.org_id);
    }
  });

  /** An organization with one team, made by the platform administrator; returns both ids. */
  async function foreignOrganization(): Promise<{ org: string; team: string }> {
    await openAs('admin', 'organizations');
    const org = await request<{ id: string }>('POST', '/admin/v1/organizations', {
      body: { name: `foreign-${crypto.randomUUID()}` },
    });
    const team = await request<{ id: string }>('POST', '/admin/v1/teams', {
      body: { org_id: org.data.id, name: 'foreign-team' },
    });
    cleanup();
    return { org: org.data.id, team: team.data.id };
  }

  async function loadFor(section: HTMLElement, field: string, value: string): Promise<void> {
    const user = userEvent.setup();
    await user.type(within(section).getByLabelText(say(`fields.${field}`)), value);
    await user.click(within(section).getByRole('button', { name: say('actions.load') }));
  }

  it('pages_tenancy::teams_under_org_lists_the_typed_organizations_teams_and_nothing_of_a_foreign_one', async () => {
    const foreign = await foreignOrganization();
    const { gateway } = await openAs('org_admin', 'organizations');
    const section = await sectionOf('organizations', 'teams_under_org');
    await loadFor(section, 'org_id', gateway.org_admin.org_id);
    const table = await within(section).findByRole('table');
    expect(within(table).getAllByText(gateway.org_admin.org_id).length).toBeGreaterThan(0);
    expect(within(table).queryByText(foreign.org)).toBeNull();
    cleanup();
    await openAs('org_admin', 'organizations');
    const again = await sectionOf('organizations', 'teams_under_org');
    await loadFor(again, 'org_id', foreign.org);
    await within(again).findByText(say('table.empty'));
    expect(within(again).queryByText('foreign-team')).toBeNull();
  });

  it('pages_tenancy::team_keys_lists_the_typed_teams_keys_and_nothing_of_a_foreign_team', async () => {
    const foreign = await foreignOrganization();
    const { gateway } = await openAs('org_admin', 'teams');
    await createKey(gateway.org_admin.team_id, 'console-team-key');
    cleanup();
    await openAs('org_admin', 'teams');
    const section = await sectionOf('teams', 'team_keys');
    await loadFor(section, 'team_id', gateway.org_admin.team_id);
    await within(section).findByText('console-team-key');
    cleanup();
    await openAs('org_admin', 'teams');
    const again = await sectionOf('teams', 'team_keys');
    await loadFor(again, 'team_id', foreign.team);
    await within(again).findByText(say('table.empty'));
    expect(within(again).queryByText('console-team-key')).toBeNull();
  });

  it('pages_tenancy::group_budget_is_a_read_only_report_of_the_scopes_access_group_balances', async () => {
    const { gateway } = await openAs('org_admin', 'access-groups');
    const section = await sectionOf('access-groups', 'group_budget');
    expect(within(section).queryByText(say('kit.unavailable'))).toBeNull();
    const user = userEvent.setup();
    await user.type(within(section).getByLabelText(say('fields.scope_type')), 'team');
    await user.type(within(section).getByLabelText(say('fields.scope_id')), gateway.org_admin.team_id);
    await user.click(within(section).getByRole('button', { name: say('actions.load') }));
    await waitFor(() => expect(within(section).queryAllByText(say('shell.loading'))).toEqual([]));
    expect(within(section).queryByRole('form', { name: say('actions.create') })).toBeNull();
    const reply = await request<{ items: { resource_kind: string }[] }>(
      'GET',
      `/admin/v1/budget-balances?scope_type=team&scope_id=${gateway.org_admin.team_id}&resource_kind=access_group`,
    );
    for (const row of reply.data.items) expect(row.resource_kind).toBe('access_group');
  });

  it('pages_tenancy::template_referrers_report_reads_the_templates_referrer_route', async () => {
    await openAs('admin', 'budgets');
    const made = await request<{ id: string }>('POST', '/admin/v1/limit-policy-templates', {
      body: { name: `console-referrers-${crypto.randomUUID()}`, policy: {} },
    });
    cleanup();
    await openAs('admin', 'budgets');
    const section = await sectionOf('budgets', 'referrers_update_together');
    expect(within(section).queryByText(say('kit.unavailable'))).toBeNull();
    await loadFor(section, 'id', made.data.id);
    // Nothing refers to the new template: the three kinds the route names are empty lists.
    await waitFor(() => expect(within(section).queryAllByText(say('shell.loading'))).toEqual([]));
    const reply = await request<{ teams: unknown[]; keys: unknown[]; end_users: unknown[]; truncated: boolean }>(
      'GET',
      `/admin/v1/limit-policy-templates/${made.data.id}/referrers`,
    );
    expect(reply.data).toEqual({ teams: [], keys: [], end_users: [], truncated: false });
  });

  it('pages_tenancy::stale_version_conflict_prompts_reload_on_every_edit_form', async () => {
    // Every edit form of this batch: a write under If-Match (read from the resource's ETag or from
    // the version the reader saw in a list), whose server answer is 409.
    const edits = Object.entries(specs)
      .filter(([page]) => (PAGES as readonly string[]).includes(page))
      .flatMap(([page, spec]) =>
        Object.entries(spec).flatMap(([fn, entry]) =>
          panelsOf(entry).flatMap((panel) =>
            panel.kind === 'form' && (panel.submit.etagFrom !== undefined || panel.submit.ifMatchFrom !== undefined)
              ? [{ page, fn, panel }]
              : [],
          ),
        ),
      );
    expect(edits.length).toBeGreaterThan(0);
    const conflict = () =>
      new Response(JSON.stringify({ error: { code: 'version_conflict', message: 'stale', details: null } }), {
        status: 409,
        headers: { 'content-type': 'application/json' },
      });
    for (const edit of edits) {
      await openAs('admin', edit.page);
      const live = runtime.fetch;
      const etagPath = (edit.panel.submit.etagFrom ?? '').replace(/\{\w+\}/g, '[^/]+');
      runtime.fetch = async (input, init) => {
        const path = new URL(String(input)).pathname;
        if (init?.method === 'PATCH' || init?.method === 'PUT') return conflict();
        if (etagPath !== '' && (init?.method ?? 'GET') === 'GET' && new RegExp(`^${etagPath}$`).test(path)) {
          return new Response('{}', { status: 200, headers: { 'content-type': 'application/json', etag: '"1"' } });
        }
        return live(input, init);
      };
      const section = await sectionOf(edit.page, edit.fn);
      const form = within(section).getByRole('form', { name: say(`actions.${edit.panel.action}`) });
      const user = userEvent.setup();
      for (const field of edit.panel.submit.fields ?? []) {
        if (field.required !== true) continue;
        const value = field.type === 'json' || field.type === 'secret_json' ? '{{}' : field.type === 'number' ? '1' : 'x';
        await user.type(within(form).getByLabelText(say(`fields.${field.label ?? field.name}`)), value);
      }
      await user.click(within(form).getByRole('button', { name: say(`actions.${edit.panel.action}`) }));
      await within(section).findByText(say('shell.conflict'));
      runtime.fetch = live;
      cleanup();
    }
  });
});
