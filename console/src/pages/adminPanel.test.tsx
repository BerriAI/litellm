import { cleanup, fireEvent, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { afterEach, beforeEach, describe, expect, it } from 'vitest';

import { runtime } from '../api/request';
import { clearBrowserCookies } from '../test/gateway';
import { renderApp, strictI18n } from '../test/harness';
import { definePageCases, entryOf, openAs, plantSecrets, say, sectionOf, settled, watchReplies, wire } from '../test/pages';
import { signIn } from '../test/harness';

beforeEach(async () => {
  await strictI18n();
});

afterEach(() => {
  cleanup();
  clearBrowserCookies();
});

const everyFeature = () => Object.fromEntries(entryOf('admin-panel').gated.map((feature) => [feature, true]));

describe('admin-panel', () => {
  definePageCases('admin-panel');

  it('pages_admin_panel::secret_values_never_render_in_any_tab', async () => {
    const gateway = wire(everyFeature());
    await signIn(gateway.admin);
    const planted = await plantSecrets(gateway);
    const replies = watchReplies();
    renderApp('/admin-panel');
    for (const fn of entryOf('admin-panel').functions) await settled(await sectionOf('admin-panel', fn));
    // The tabs read real data (IdP list, e-mail domains, settings documents), and none of it, nor
    // any secret the gateway holds, is on the page.
    expect(screen.queryAllByRole('table').length + screen.queryAllByRole('alert').length).toBeGreaterThan(0);
    const text = document.body.textContent ?? '';
    for (const value of [...planted, ...replies.secrets()]) expect(text).not.toContain(value);
  });

  it('pages_admin_panel::scim_token_plaintext_is_shown_once_and_not_after_reload', async () => {
    // The gateway's one-time issue of the plaintext is covered against the real use cases by
    // http_identity::admin_scim (the server binary trusts only production license keys, so a
    // licensed SCIM provider cannot exist in this process); here the page's handling of such a
    // reply is checked with that one POST answered in the gateway's own shape.
    const token = 'scim-9f1c2b7e4a5d41c8a0b3';
    const provider = 'idp-under-test';
    const tokens = `/admin/v1/identity-providers/${provider}/scim-tokens`;
    const issue = async () => {
      await openAs('admin', 'admin-panel', everyFeature());
      const live = runtime.fetch;
      runtime.fetch = async (input, init) => {
        const path = new URL(String(input)).pathname;
        const json = (body: unknown, status = 200) =>
          new Response(JSON.stringify(body), { status, headers: { 'content-type': 'application/json' } });
        if (path === tokens && init?.method === 'POST') {
          return json({ id: 'tok-1', token, prefix: 'scim-9f1c', expires_at: '2027-01-01T00:00:00Z' }, 201);
        }
        if (path === tokens) return json({ items: [{ id: 'tok-1', prefix: 'scim-9f1c', revoked_at: null }] });
        return live(input, init);
      };
      return sectionOf('admin-panel', 'scim_tokens_shown_once');
    };
    const section = await issue();
    const user = userEvent.setup();
    await user.type(within(section).getByLabelText(say('fields.idp_id')), provider);
    await user.click(within(section).getByRole('button', { name: say('actions.load') }));
    await user.type(await within(section).findByLabelText(say('fields.body')), '{{}');
    await user.click(within(section).getByRole('button', { name: say('actions.create') }));
    const notice = await within(section).findByRole('status', { name: say('kit.secretTitle') });
    expect(within(notice).getByText(token)).toBeInTheDocument();
    await user.click(within(notice).getByRole('button', { name: say('kit.secretDone') }));
    expect(document.body.textContent).not.toContain(token);
    cleanup();
    const again = await issue();
    await user.type(within(again).getByLabelText(say('fields.idp_id')), provider);
    await user.click(within(again).getByRole('button', { name: say('actions.load') }));
    await within(again).findByText('scim-9f1c');
    expect(document.body.textContent).not.toContain(token);
  });

  it('pages_admin_panel::a_write_that_would_lock_the_caller_out_is_sent_again_only_after_confirmation', async () => {
    // The gateway answers `lockout_warning` with the caller address and the allowlist; the page
    // shows both and repeats the write with `X-Confirm-Lockout: true` only on confirmation.
    await openAs('admin', 'admin-panel', everyFeature());
    const sent: { confirm: string | null }[] = [];
    const live = runtime.fetch;
    runtime.fetch = async (input, init) => {
      const path = new URL(String(input)).pathname;
      if (path === '/admin/v1/platform-settings/auth' && init?.method === 'PATCH') {
        const confirm = new Headers(init.headers).get('x-confirm-lockout');
        sent.push({ confirm });
        if (confirm !== 'true') {
          return new Response(
            JSON.stringify({ error: { code: 'lockout_warning', message: 'lock out', details: { client_ip: '203.0.113.9', allowlist: ['198.51.100.0/24'] } } }),
            { status: 409, headers: { 'content-type': 'application/json' } },
          );
        }
        return new Response(JSON.stringify({ version: 2 }), { status: 200, headers: { 'content-type': 'application/json' } });
      }
      return live(input, init);
    };
    const section = await sectionOf('admin-panel', 'platform_ip_allowlist_with_lockout_confirmation');
    await settled(section);
    const user = userEvent.setup();
    await user.click(within(section).getByRole('button', { name: say('actions.save') }));
    await within(section).findByText('198.51.100.0/24');
    expect(sent).toEqual([{ confirm: null }]);
    await user.click(within(section).getByRole('button', { name: say('actions.confirm_lockout') }));
    await waitFor(() => expect(sent).toEqual([{ confirm: null }, { confirm: 'true' }]));
  });

  it('admin-panel::plugin_list_and_enable_sends_the_row_version_as_if_match_and_only_the_flag', async () => {
    await openAs('admin', 'admin-panel', everyFeature());
    const sent: { method: string; ifMatch: string | null; body: unknown }[] = [];
    const live = runtime.fetch;
    runtime.fetch = async (input, init) => {
      const path = new URL(String(input)).pathname;
      const json = (body: unknown) =>
        new Response(JSON.stringify(body), { status: 200, headers: { 'content-type': 'application/json' } });
      if (path === '/admin/v1/ui-plugins' && (init?.method ?? 'GET') === 'GET') {
        return json({
          items: [{ id: 'pl-1', name: 'one', display_name: null, url: 'https://plugin.example.test/app', enabled: true, version: 3 }],
          next_cursor: null,
        });
      }
      if (path === '/admin/v1/ui-plugins/pl-1' && init?.method === 'PATCH') {
        sent.push({
          method: 'PATCH',
          ifMatch: new Headers(init.headers).get('if-match'),
          body: JSON.parse(String(init.body)),
        });
        return json({ id: 'pl-1', enabled: false, version: 4 });
      }
      return live(input, init);
    };
    cleanup();
    renderApp('/admin-panel');
    const section = await sectionOf('admin-panel', 'plugin_list_and_enable');
    const user = userEvent.setup();
    await user.click(await within(section).findByRole('button', { name: `${say('actions.disable')} pl-1` }));
    await waitFor(() => expect(sent).toHaveLength(1));
    expect(sent[0]).toEqual({ method: 'PATCH', ifMatch: '"3"', body: { enabled: false } });
  });

  it('admin-panel::plugin_frame_is_sandboxed_and_the_claim_goes_only_to_the_plugin_origin', async () => {
    const claim = 'claim-sealed-0123456789abcdef';
    const asked: string[] = [];
    await openAs('admin', 'admin-panel', everyFeature());
    const live = runtime.fetch;
    runtime.fetch = async (input, init) => {
      const url = new URL(String(input));
      const json = (body: unknown) =>
        new Response(JSON.stringify(body), { status: 200, headers: { 'content-type': 'application/json' } });
      if (url.pathname === '/api/plugins') {
        return json([{ name: 'one', display_name: 'Plugin One', url: 'https://plugin.example.test/app' }]);
      }
      if (url.pathname === '/api/plugins/auth-token') {
        asked.push(url.searchParams.get('plugin_name') ?? '');
        return json({ session_claim: claim });
      }
      return live(input, init);
    };
    cleanup();
    renderApp('/admin-panel');
    const section = await sectionOf('admin-panel', 'plugin_list_and_enable');
    const user = userEvent.setup();
    await user.selectOptions(await within(section).findByLabelText(say('fields.plugin')), 'one');
    const frame = await within(section).findByTitle('Plugin One');
    expect(frame.getAttribute('sandbox')).toBe('allow-scripts allow-same-origin allow-forms allow-popups');
    expect(frame.getAttribute('allow')).toBe('clipboard-write');
    expect(frame.getAttribute('src')).toBe('https://plugin.example.test/app/');
    await waitFor(() => expect(asked).toEqual(['one']));
    const posted: [unknown, string][] = [];
    Object.defineProperty(frame, 'contentWindow', {
      configurable: true,
      value: { postMessage: (message: unknown, origin: string) => posted.push([message, origin]) },
    });
    fireEvent.load(frame);
    expect(posted).toEqual([[{ type: 'litellm-auth', session_claim: claim }, 'https://plugin.example.test']]);
    // The claim is in no URL, no storage and nowhere on the page.
    expect(frame.getAttribute('src')).not.toContain(claim);
    expect(window.location.href).not.toContain(claim);
    const stored = [window.localStorage, window.sessionStorage].flatMap((storage) =>
      Object.keys(storage).map((key) => `${key}=${storage.getItem(key) ?? ''}`),
    );
    expect(stored.join('\n')).not.toContain(claim);
    expect(document.body.textContent).not.toContain(claim);
  });
});
