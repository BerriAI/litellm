import { cleanup, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { afterEach, beforeEach, describe, expect, it } from 'vitest';

import { request } from '../api/request';
import { clearBrowserCookies } from '../test/gateway';
import { signIn, strictI18n } from '../test/harness';
import { definePageCases, openAs, say, sectionOf, settled, watchReplies, wire } from '../test/pages';
import { panelsOf } from './kit/types';
import { specs } from './registry';

beforeEach(async () => {
  await strictI18n();
});

afterEach(() => {
  cleanup();
  clearBrowserCookies();
});

const PAGES = [
  'models-and-endpoints',
  'router-settings',
  'cost-tracking',
  'caching',
  'api-reference',
  'transform-request',
] as const;

/** Written by the planted credential and typed into its form: nothing the page shows may hold it. */
const CANARY = 'sk-console-canary-0123456789';

interface Item {
  id: string;
  name?: string;
  owner_org_id?: string | null;
}

const items = async (path: string): Promise<Item[]> =>
  (await request<{ items: Item[] }>('GET', path)).data.items;

describe('models', () => {
  for (const id of PAGES) describe(id, () => definePageCases(id));

  it('pages_models::credential_payload_never_renders', async () => {
    const gateway = wire();
    await signIn(gateway.admin);
    await request('POST', '/admin/v1/credentials', {
      body: { name: 'planted-credential', kind: 'api_key', payload: { api_key: CANARY } },
      idempotencyKey: crypto.randomUUID(),
    });
    cleanup();
    await openAs('admin', 'models-and-endpoints');
    const replies = watchReplies();
    const section = await sectionOf('models-and-endpoints', 'credentials_without_payload_readback');
    await settled(section);
    await within(section).findByText('planted-credential');
    // The payload is typed into a masked field, sent once, and gone from the form and the page.
    const payload = within(section).getAllByLabelText(say('fields.payload'))[0] as HTMLElement;
    expect(payload).toHaveAttribute('type', 'password');
    const user = userEvent.setup();
    const typed = 'sk-typed-in-the-form-9876543210';
    await user.type(within(section).getAllByLabelText(say('fields.name'))[0] as HTMLElement, 'typed-credential');
    await user.type(within(section).getAllByLabelText(say('fields.kind'))[0] as HTMLElement, 'api_key');
    await user.type(payload, JSON.stringify({ api_key: typed }).replaceAll('{', '{{'));
    await user.click(within(section).getAllByRole('button', { name: say('actions.create') })[0] as HTMLElement);
    await within(section).findByText('typed-credential');
    expect(payload).toHaveValue('');
    const text = document.body.textContent ?? '';
    for (const secret of [CANARY, typed, ...replies.secrets()]) expect(text).not.toContain(secret);
    // Nor does the gateway return it: a credential read by id carries metadata only.
    const created = (await items('/admin/v1/credentials')).find((c) => c.name === 'typed-credential');
    const read = await request<Record<string, unknown>>('GET', `/admin/v1/credentials/${created?.id ?? ''}`);
    expect(JSON.stringify(read.data)).not.toContain(typed);
  });

  it('pages_models::org_admin_sees_only_private_groups_and_global_read_only', async () => {
    const gateway = wire();
    await signIn(gateway.admin);
    const made = async (name: string, owner?: string) =>
      (
        await request<{ id: string }>('POST', '/admin/v1/model-groups', {
          body: { name, ...(owner === undefined ? {} : { owner_org_id: owner }) },
          idempotencyKey: crypto.randomUUID(),
        })
      ).data.id;
    const globalGroup = await made('global-group-for-org-admin');
    await made('private-group-of-org', gateway.org_admin.org_id);
    cleanup();
    clearBrowserCookies();
    await openAs('org_admin', 'models-and-endpoints');
    const section = await sectionOf('models-and-endpoints', 'group_and_deployment_crud_enable_disable');
    await within(section).findByText('private-group-of-org');
    // Every group the console lists is the organization's own or global; none is another's.
    const listed = await items('/admin/v1/model-groups');
    for (const item of listed) expect([null, gateway.org_admin.org_id]).toContain(item.owner_org_id ?? null);
    // A global group is read-only to an organization administrator: the gateway refuses the write.
    const refused = await request('DELETE', `/admin/v1/model-groups/${globalGroup}`).catch((error: unknown) => error);
    expect([403, 404]).toContain((refused as { status?: number }).status);
    cleanup();
    clearBrowserCookies();
    const again = wire();
    await signIn(again.admin);
    expect((await items('/admin/v1/model-groups')).some((item) => item.id === globalGroup)).toBe(true);
  });


  it('pages_models::router_profile_validate_itemizes_every_rule_and_an_org_admin_cannot_write_a_global_profile', async () => {
    const gateway = wire();
    await signIn(gateway.admin);
    const report = await request<{ valid: boolean; issues: { path: string; code: string }[] }>(
      'POST',
      '/admin/v1/router-profiles/validate',
      { body: { kind: 'semantic', config: { routes: [], embedding_model: 'no-such-group' }, default_target: 'no-such-group' } },
    );
    expect(report.data.valid).toBe(false);
    expect(report.data.issues.map((issue) => issue.path)).toEqual(expect.arrayContaining(['routes', 'embedding_model', 'default_target']));
    expect((await items('/admin/v1/router-profiles')).length).toBe(0);
    cleanup();
    clearBrowserCookies();
    await openAs('org_admin', 'models-and-endpoints');
    const section = await sectionOf('models-and-endpoints', 'smart_router_config_test_validate');
    await settled(section);
    expect(within(section).getAllByRole('button', { name: say('actions.create') }).length).toBeGreaterThan(0);
    const refused = await request('POST', '/admin/v1/router-profiles', {
      body: { name: 'global-router', kind: 'adaptive', config: {} },
      idempotencyKey: crypto.randomUUID(),
    }).catch((error: unknown) => error);
    expect((refused as { status?: number }).status).toBe(403);
  });

  it('pages_models::router_test_routing_posts_to_the_live_route_and_is_not_marked_unavailable', () => {
    const panels = panelsOf(specs['models-and-endpoints']?.['smart_router_config_test_validate']);
    expect(panels.some((panel) => panel.kind === 'unavailable')).toBe(false);
    const test = panels.find((panel) => panel.kind === 'form' && panel.action === 'test_routing');
    expect(test?.kind).toBe('form');
    if (test?.kind !== 'form') return;
    expect(test.submit.method).toBe('POST');
    expect(test.submit.path).toBe('/admin/v1/router-profiles/test-routing');
    expect(test.submit.fields?.filter((field) => field.required === true).map((field) => field.name)).toEqual(['model', 'team_id']);
    // A team administrator may test in their own team, so the control waits on no permission of the console.
    expect(test.submit.needs).toBeUndefined();
  });

  it('pages_models::api_reference_renders_documents_as_text_with_no_remote_assets', async () => {
    const { view } = await openAs('admin', 'api-reference');
    const section = await sectionOf('api-reference', 'admin_and_data_plane_documents');
    const admin = await within(section).findByRole('group', { name: say('widgets.api_reference_admin') });
    const dataPlane = await within(section).findByRole('group', { name: say('widgets.api_reference_data_plane') });
    await waitFor(() => expect(within(admin).queryAllByRole('row').length).toBeGreaterThan(1));
    await waitFor(() => expect(within(dataPlane).queryAllByRole('row').length).toBeGreaterThan(1));
    expect(within(admin).getAllByText('/admin/v1/keys').length).toBeGreaterThan(0);
    // The whole document is available as text, and markup in it stays text.
    const user = userEvent.setup();
    await user.click(within(admin).getByRole('button', { name: say('actions.show_document') }));
    const raw = admin.querySelector('pre');
    expect(raw?.textContent ?? '').toContain('"openapi"');
    expect(raw?.querySelector('*')).toBeNull();
    // Nothing is loaded from elsewhere: no image, frame, embed or script, and no link to another origin.
    expect(view.container.querySelectorAll('img, iframe, object, embed, script, link, video, audio, source').length).toBe(0);
    const remote = [...view.container.querySelectorAll('[src], [href]')].filter((element) =>
      /^(https?:)?\/\//.test(element.getAttribute('src') ?? element.getAttribute('href') ?? ''),
    );
    expect(remote).toEqual([]);
    expect(screen.queryByText(say('shell.failed'))).toBeNull();
  });
});
