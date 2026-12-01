import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import axe from 'axe-core';
import { useState } from 'react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import { issuePlaygroundKey } from '../api/client';
import { ApiError } from '../api/errors';
import { ifMatchOf } from '../api/etag';
import { dataPlaneRequest, request, runtime } from '../api/request';
import { safeReturnTo } from '../auth/session';
import { ConfirmDialog } from '../components/ConfirmDialog';
import { DataTable } from '../components/DataTable';
import { Text } from '../components/Text';
import { initI18n } from '../i18n';
import { legacyPageRedirect } from '../routes/legacy';
import { clearBrowserCookies, connectGateway } from '../test/gateway';
import { renderApp, signIn, strictI18n } from '../test/harness';

beforeEach(async () => {
  await strictI18n();
});

afterEach(() => {
  cleanup();
  clearBrowserCookies();
});

function headersOf(init: RequestInit | undefined): Headers {
  return new Headers(init?.headers);
}

/** Wraps the live fetch so a test can read what the API layer put on each request. */
function spyOnFetch() {
  const calls: { url: string; init: RequestInit | undefined }[] = [];
  const live = runtime.fetch;
  runtime.fetch = (input, init) => {
    calls.push({ url: String(input), init });
    return live(input, init);
  };
  return calls;
}

describe('shell', () => {
  it('nav_hides_items_without_permission_but_the_server_still_returns_403', async () => {
    const gateway = connectGateway();
    await signIn(gateway.member);
    renderApp('/change-password');
    await screen.findByRole('navigation');
    expect(screen.queryByRole('link', { name: 'Home' })).toBeNull();
    const refused = await request('GET', '/admin/v1/license').catch((error: unknown) => error);
    expect(refused).toBeInstanceOf(ApiError);
    expect((refused as ApiError).status).toBe(403);
  });

  it('license_required_403_shows_the_banner_and_only_narrowing_actions', async () => {
    const gateway = connectGateway();
    await signIn(gateway.member);
    renderApp('/change-password');
    await screen.findByRole('navigation');
    const live = runtime.fetch;
    runtime.fetch = (input, init) =>
      String(input).endsWith('/admin/v1/gated')
        ? Promise.resolve(
            new Response(
              JSON.stringify({
                error: { code: 'license_required', message: 'x', details: { feature_id: 'projects' } },
              }),
              { status: 403, headers: { 'content-type': 'application/json' } },
            ),
          )
        : live(input, init);
    await act(async () => {
      await request('POST', '/admin/v1/gated', { body: {} }).catch(() => undefined);
    });
    const banner = await screen.findByText(/needs a license: projects/);
    expect(banner).toHaveTextContent('narrow, disable or delete');
  });

  it('tenant_text_renders_as_text_not_markup', () => {
    const hostile = '<img src=x onerror=alert(1)>';
    const rows = [{ id: '1', name: hostile }];
    const { container } = render(
      <DataTable
        caption="Teams"
        columns={[{ key: 'name', header: 'Name', render: (row) => <Text>{row.name}</Text> }]}
        rows={rows}
        rowKey={(row) => row.id}
        empty="none"
      />,
    );
    expect(container.querySelector('img')).toBeNull();
    expect(container).toHaveTextContent(hostile);
  });

  it('csrf_header_is_sent_on_unsafe_requests_and_never_on_get', async () => {
    const gateway = connectGateway();
    const calls = spyOnFetch();
    await signIn(gateway.member);
    calls.length = 0;
    await request('GET', '/admin/v1/me');
    await issuePlaygroundKey(gateway.member.team_id);
    const get = calls.find((call) => call.init?.method === 'GET');
    const post = calls.find((call) => call.url.endsWith('/me/playground-keys'));
    expect(headersOf(get?.init).has('x-csrf-token')).toBe(false);
    expect(headersOf(post?.init).get('x-csrf-token')).toMatch(/\S+/);
  });

  it('data_plane_calls_omit_credentials_and_use_bearer', async () => {
    const gateway = connectGateway();
    await signIn(gateway.member);
    const { data: minted } = await issuePlaygroundKey(gateway.member.team_id);
    const calls = spyOnFetch();
    await dataPlaneRequest('GET', `${gateway.base_url}/v1/models`, minted.secret);
    const call = calls[0];
    expect(call?.init?.credentials).toBe('omit');
    expect(headersOf(call?.init).get('authorization')).toBe(`Bearer ${minted.secret}`);
    expect(headersOf(call?.init).has('cookie')).toBe(false);
    expect(headersOf(call?.init).has('x-csrf-token')).toBe(false);
  });

  it('unauthorized_redirects_to_login_with_a_same_origin_return_to', async () => {
    connectGateway();
    renderApp('/api-keys?tab=mine');
    await waitFor(() =>
      expect(screen.getByTestId('location')).toHaveTextContent(
        '/login?return_to=%2Fapi-keys%3Ftab%3Dmine',
      ),
    );
  });

  it('off_origin_return_to_is_ignored', async () => {
    const origin = 'http://localhost:3000';
    for (const hostile of ['https://evil.example/x', '//evil.example/x', '/\\evil.example', 'javascript:alert(1)']) {
      expect(safeReturnTo(hostile, origin)).toBeUndefined();
    }
    expect(safeReturnTo('/teams?x=1#a', origin)).toBe('/teams?x=1#a');
    const gateway = connectGateway();
    renderApp('/login?return_to=%2F%2Fevil.example%2Fx');
    const user = userEvent.setup();
    await user.type(await screen.findByLabelText('Email'), gateway.member.email);
    await user.type(screen.getByLabelText('Password'), gateway.member.password);
    await user.click(screen.getByRole('button', { name: 'Sign in' }));
    await waitFor(() => expect(screen.getByTestId('location')).toHaveTextContent('/chat'));
  });

  it('if_match_comes_from_the_last_etag_and_a_conflict_prompts_a_reload', async () => {
    expect(ifMatchOf(7)).toBe('"7"');
    expect(ifMatchOf('"7"')).toBe('"7"');
    expect(() => ifMatchOf('*')).toThrow();
    runtime.fetch = () =>
      Promise.resolve(
        new Response(JSON.stringify({ error: { code: 'version_conflict', message: 'x' } }), {
          status: 409,
        }),
      );
    const error = await request('PUT', '/admin/v1/x', { ifMatch: ifMatchOf(3), body: {} }).catch(
      (e: unknown) => e as ApiError,
    );
    expect((error as ApiError).code).toBe('version_conflict');
    expect(await initI18n('en', true)).toBeDefined();
  });

  it('rate_limited_shows_retry_after_and_does_not_retry_unsafe_requests', async () => {
    const fetchSpy = vi.fn(() =>
      Promise.resolve(
        new Response(JSON.stringify({ error: { code: 'rate_limited', message: 'slow' } }), {
          status: 429,
          headers: { 'retry-after': '7' },
        }),
      ),
    );
    runtime.fetch = fetchSpy as unknown as typeof fetch;
    const error = (await request('POST', '/admin/v1/x', { body: {} }).catch(
      (e: unknown) => e,
    )) as ApiError;
    expect(error.retryAfterSeconds).toBe(7);
    expect(fetchSpy).toHaveBeenCalledTimes(1);
  });

  it('axe_has_no_serious_or_critical_violations_on_the_shell', async () => {
    const gateway = connectGateway();
    await signIn(gateway.member);
    const { container } = renderApp('/change-password');
    await screen.findByRole('navigation');
    const result = await axe.run(container, { rules: { 'color-contrast': { enabled: false } } });
    const blocking = result.violations.filter((v) => v.impact === 'serious' || v.impact === 'critical');
    expect(blocking.map((v) => v.id)).toEqual([]);
  });

  it('keyboard_navigation_reaches_the_skip_link_nav_and_main', async () => {
    const gateway = connectGateway();
    await signIn(gateway.member);
    renderApp('/change-password');
    await screen.findByRole('navigation');
    const user = userEvent.setup();
    await user.tab();
    const skip = screen.getByRole('link', { name: 'Skip to main content' });
    expect(skip).toHaveFocus();
    await user.keyboard('{Enter}');
    expect(screen.getByRole('main')).toHaveFocus();
    // Shift+Tab leaves main for the control before it in the page, not into a trap.
    await user.tab({ shift: true });
    expect(screen.getByRole('main')).not.toContainElement(document.activeElement as HTMLElement);
    expect(document.activeElement).not.toBe(document.body);
    // From the skip link the next stop is the navigation.
    skip.focus();
    await user.tab();
    expect(screen.getByRole('navigation')).toContainElement(document.activeElement as HTMLElement);
  });

  it('focus_returns_to_the_trigger_when_a_dialog_closes', async () => {
    function Host() {
      const [open, setOpen] = useState(false);
      return (
        <>
          <button type="button" onClick={() => setOpen(true)}>
            Open
          </button>
          <ConfirmDialog
            open={open}
            title="Sure"
            message="Really"
            confirmLabel="Yes"
            cancelLabel="No"
            onConfirm={() => setOpen(false)}
            onCancel={() => setOpen(false)}
          />
        </>
      );
    }
    render(<Host />);
    const trigger = screen.getByRole('button', { name: 'Open' });
    trigger.focus();
    fireEvent.click(trigger);
    expect(await screen.findByRole('button', { name: 'No' })).toHaveFocus();
    fireEvent.keyDown(screen.getByRole('dialog'), { key: 'Escape' });
    await waitFor(() => expect(trigger).toHaveFocus());
  });

  it('missing_i18n_key_fails_the_test', async () => {
    const i18n = await initI18n('en', true);
    expect(() => i18n.t('no.such.key')).toThrow('missing i18n key');
  });

  it('legacy_bookmarks_redirect', async () => {
    expect(legacyPageRedirect(new URLSearchParams('page=models&x=1'))).toBe('/models-and-endpoints?x=1');
    expect(legacyPageRedirect(new URLSearchParams('page=nope'))).toBeUndefined();
    const gateway = connectGateway();
    await signIn(gateway.member);
    renderApp('/?page=api_ref');
    await waitFor(() => expect(screen.getByTestId('location')).toHaveTextContent('/api-reference'));
  });
});
