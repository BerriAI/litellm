import { cleanup, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import axe from 'axe-core';
import { afterEach, beforeEach, describe, expect, it } from 'vitest';

import { request, runtime } from '../api/request';
import { ApiError } from '../api/errors';
import { clearBrowserCookies } from '../test/gateway';
import { FakeModel, wireModel } from '../test/fakeModel';
import { renderApp, signIn, strictI18n } from '../test/harness';
import { definePageCases, entryOf, openAs, say, sectionOf, wire } from '../test/pages';

let model: FakeModel;

beforeEach(async () => {
  await strictI18n();
  model = new FakeModel();
  await model.start();
  window.localStorage.clear();
  window.sessionStorage.clear();
});

afterEach(async () => {
  cleanup();
  clearBrowserCookies();
  await model.stop();
});

async function openChat(who: 'member' | 'org_admin' = 'member') {
  const gateway = wire();
  wireModel(model, gateway);
  await signIn(gateway[who]);
  renderApp('/chat');
  await screen.findByRole('heading', { level: 1, name: say('nav.chat') });
  await waitFor(() => expect(screen.getByLabelText(say('fields.model'))).toHaveValue('model-a'));
  return { gateway, user: userEvent.setup() };
}

async function ask(user: ReturnType<typeof userEvent.setup>, text: string) {
  await user.type(screen.getByLabelText(say('fields.message')), text);
  await user.click(screen.getByRole('button', { name: say('actions.send') }));
}

describe('top', () => {
  for (const id of ['chat-api-keys', 'chat-usage', 'chat-integrations', 'chat-logs', 'chat-credentials', 'connect', 'mcp-oauth-callback']) {
    describe(id, () => definePageCases(id));
  }
  for (const id of ['model_hub', 'model_hub_table']) {
    describe(id, () => definePageCases(id, 'public'));
  }

  it('login::allowed', async () => {
    wire();
    renderApp('/login');
    await screen.findByRole('heading', { level: 1, name: say('login.title') });
    for (const fn of entryOf('login').functions) await sectionOf('login', fn);
  });

  it('login::local_login', async () => {
    const gateway = wire();
    renderApp('/login');
    const user = userEvent.setup();
    await user.type(await screen.findByLabelText(say('login.email')), gateway.member.email);
    await user.type(screen.getByLabelText(say('login.password')), gateway.member.password);
    await user.click(screen.getByRole('button', { name: say('login.submit') }));
    await waitFor(() => expect(screen.getByTestId('location')).toHaveTextContent('/chat'));
  });

  it('login::sso_redirect', async () => {
    wire();
    renderApp('/login');
    const section = await sectionOf('login', 'sso_redirect');
    await waitFor(() => expect(within(section).queryAllByRole('link').length + within(section).queryAllByText(say('login.noProviders')).length).toBeGreaterThan(0));
    for (const link of within(section).queryAllByRole('link')) {
      expect(link.getAttribute('href')).toMatch(/^\/auth\/v1\/(oidc|saml)\/[^/]+\/login$/);
    }
  });

  it('login::bootstrap_wizard', async () => {
    wire();
    renderApp('/login');
    const section = await sectionOf('login', 'bootstrap_wizard');
    // The seeded gateway has its administrator: the wizard says so and offers no form.
    await within(section).findByText(say('login.initialized'));
    expect(within(section).queryByLabelText(say('fields.master_key'))).toBeNull();
  });

  it('login::login_error_codes', async () => {
    const gateway = wire();
    renderApp('/login');
    const user = userEvent.setup();
    await user.type(await screen.findByLabelText(say('login.email')), gateway.member.email);
    await user.type(screen.getByLabelText(say('login.password')), 'not-the-password');
    await user.click(screen.getByRole('button', { name: say('login.submit') }));
    const field = await screen.findByLabelText(say('login.password'));
    await waitFor(() => expect(field).toHaveAccessibleDescription(say('login.failed')));
  });

  it('login::denied', async () => {
    wire();
    const refused = await request('GET', '/admin/v1/me').catch((error: unknown) => error);
    expect((refused as ApiError).status).toBe(401);
  });

  it('login::no_license_controls', async () => {
    wire();
    const { container } = renderApp('/login');
    const section = await sectionOf('login', 'sso_redirect');
    // The gateway lists only the providers its license allows: the page has no control of its own to withhold.
    await waitFor(() => expect(within(section).queryAllByRole('link').length + within(section).queryAllByText(say('login.noProviders')).length).toBeGreaterThan(0));
    expect(container.querySelectorAll('[data-gated]')).toHaveLength(0);
    expect(entryOf('login').gated).toEqual([]);
  });

  it('login::axe_has_no_serious_or_critical_violations', async () => {
    wire();
    const { container } = renderApp('/login');
    await sectionOf('login', 'login_error_codes');
    const result = await axe.run(container, { rules: { 'color-contrast': { enabled: false } } });
    expect(result.violations.filter((v) => v.impact === 'serious' || v.impact === 'critical').map((v) => v.id)).toEqual([]);
  });

  it('onboarding::allowed', async () => {
    wire();
    renderApp('/onboarding');
    await screen.findByRole('heading', { level: 1, name: say('nav.onboarding') });
    for (const fn of entryOf('onboarding').functions) await sectionOf('onboarding', fn);
    await screen.findByText(say('pages.onboarding.no_link'));
  });

  it('onboarding::get_token_and_set_password', async () => {
    wire();
    renderApp('/onboarding?invite_link=not-an-invitation');
    const section = await sectionOf('onboarding', 'get_token_and_set_password');
    // A link the gateway does not know is refused by the gateway, and no password form appears.
    await within(section).findByRole('alert');
    expect(within(section).queryByLabelText(say('fields.new_password'))).toBeNull();
  });

  it('onboarding::existing_account_accept', async () => {
    wire();
    renderApp('/onboarding');
    const section = await sectionOf('onboarding', 'existing_account_accept');
    within(section).getByText(say('kit.unavailable'));
  });

  it('onboarding::sso_link_for_enforced_org', async () => {
    wire();
    renderApp('/onboarding');
    const section = await sectionOf('onboarding', 'sso_link_for_enforced_org');
    await within(section).findByText(say('pages.onboarding.no_sso'));
  });

  it('onboarding::denied', async () => {
    wire();
    const refused = await request('POST', '/onboarding/claim_token', {
      body: { invitation_link: 'x', password: 'x' },
    }).catch((error: unknown) => error);
    expect((refused as ApiError).status).toBeGreaterThanOrEqual(400);
  });

  it('onboarding::no_license_controls', async () => {
    wire();
    const { container } = renderApp('/onboarding');
    await screen.findByRole('heading', { level: 1, name: say('nav.onboarding') });
    expect(container.querySelectorAll('[data-gated]')).toHaveLength(0);
    expect(entryOf('onboarding').gated).toEqual([]);
  });

  it('onboarding::axe_has_no_serious_or_critical_violations', async () => {
    wire();
    const { container } = renderApp('/onboarding?invite_link=x');
    await screen.findByRole('heading', { level: 1, name: say('nav.onboarding') });
    const result = await axe.run(container, { rules: { 'color-contrast': { enabled: false } } });
    expect(result.violations.filter((v) => v.impact === 'serious' || v.impact === 'critical').map((v) => v.id)).toEqual([]);
  });

  it('pages_top::onboarding_uses_the_p6_routes_not_a_second_set', async () => {
    wire();
    const seen: string[] = [];
    const live = runtime.fetch;
    runtime.fetch = (input, init) => {
      seen.push(new URL(String(input)).pathname);
      return live(input, init);
    };
    renderApp('/onboarding?invite_link=x');
    await sectionOf('onboarding', 'get_token_and_set_password');
    await waitFor(() => expect(seen).toContain('/onboarding/get_token'));
    for (const path of seen) {
      expect(path.startsWith('/onboarding/') || path === '/ui/v1/config' || path === '/admin/v1/me').toBe(true);
    }
  });

  it('chat::allowed', async () => {
    await openChat();
    for (const fn of entryOf('chat').functions) await sectionOf('chat', fn);
  });

  it('chat::model_select', async () => {
    await openChat();
    const select = screen.getByLabelText(say('fields.model'));
    expect(within(select).getAllByRole('option').map((option) => option.textContent)).toEqual(['model-a', 'model-b']);
  });

  it('chat::multi_turn_stream', async () => {
    const { user } = await openChat();
    model.says.push('first answer', 'second answer');
    await ask(user, 'hello');
    await screen.findByText(/first answer/);
    await ask(user, 'and again');
    await screen.findByText(/second answer/);
    const second = model.completions()[1]?.body;
    expect(second?.stream).toBe(true);
    expect(second?.messages?.map((message) => message.role)).toEqual(['user', 'assistant', 'user']);
  });

  it('chat::mcp_attach', async () => {
    await openChat();
    const section = await sectionOf('chat', 'mcp_attach');
    within(section).getByText(say('kit.unavailable'));
  });

  it('chat::attachments', async () => {
    const { user } = await openChat();
    const png = new File([new Uint8Array([137, 80, 78, 71])], 'pixel.png', { type: 'image/png' });
    await user.upload(screen.getByLabelText(say('fields.attachment')), png);
    await ask(user, 'what is this');
    await waitFor(() => expect(model.completions()).toHaveLength(1));
    const content = model.completions()[0]?.body?.messages?.[0]?.content as { type: string }[];
    expect(content.map((part) => part.type)).toEqual(['text', 'image_url']);
  });

  it('chat::playground_key_in_memory_only', async () => {
    const { user } = await openChat();
    await ask(user, 'hi');
    await waitFor(() => expect(model.completions()).toHaveLength(1));
    const bearer = model.completions()[0]?.authorization ?? '';
    expect(bearer).toMatch(/^Bearer \S+/);
    const secret = bearer.slice('Bearer '.length);
    const stored = [window.localStorage, window.sessionStorage].flatMap((storage) =>
      Object.keys(storage).map((key) => `${key}=${storage.getItem(key) ?? ''}`),
    );
    expect(stored.join('\n')).not.toContain(secret);
    expect(document.cookie).not.toContain(secret);
  });

  it('pages_top::playground_key_is_never_written_to_browser_storage', async () => {
    const { user } = await openChat();
    await ask(user, 'hi');
    await waitFor(() => expect(model.completions()).toHaveLength(1));
    const secret = (model.completions()[0]?.authorization ?? '').slice('Bearer '.length);
    expect(typeof indexedDB === 'undefined' || (await indexedDB.databases()).length === 0).toBe(true);
    expect(JSON.stringify({ ...window.localStorage, ...window.sessionStorage })).not.toContain(secret);
  });

  it('pages_top::chat_never_uses_the_session_cookie_for_inference', async () => {
    const { user } = await openChat();
    await ask(user, 'hi');
    await waitFor(() => expect(model.completions()).toHaveLength(1));
    for (const call of model.seen) {
      expect(call.cookie).toBeUndefined();
      expect(call.authorization).toMatch(/^Bearer /);
    }
  });

  it('chat::denied', async () => {
    wire();
    renderApp('/chat');
    await waitFor(() => expect(screen.getByTestId('location')).toHaveTextContent(/^\/login/));
  });

  it('chat::no_license_controls', async () => {
    await openChat();
    expect(document.querySelectorAll('[data-gated]')).toHaveLength(0);
    expect(entryOf('chat').gated).toEqual([]);
  });

  it('chat::axe_has_no_serious_or_critical_violations', async () => {
    await openChat();
    const result = await axe.run(document.body, { rules: { 'color-contrast': { enabled: false } } });
    expect(result.violations.filter((v) => v.impact === 'serious' || v.impact === 'critical').map((v) => v.id)).toEqual([]);
  });

  it('chat-models::models_with_price_and_context', async () => {
    const gateway = wire();
    wireModel(model, gateway);
    await signIn(gateway.member);
    renderApp('/chat/models');
    await screen.findByText('model-a');
    screen.getByText('model-b');
    screen.getByText(say('pages.chat-models.price_missing'));
  });

  it('chat-models::allowed', async () => {
    const gateway = wire();
    wireModel(model, gateway);
    await signIn(gateway.member);
    renderApp('/chat/models');
    await sectionOf('chat-models', 'models_with_price_and_context');
  });

  it('chat-models::denied', async () => {
    wire();
    renderApp('/chat/models');
    await waitFor(() => expect(screen.getByTestId('location')).toHaveTextContent(/^\/login/));
  });

  it('chat-models::no_license_controls', async () => {
    const gateway = wire();
    wireModel(model, gateway);
    await signIn(gateway.member);
    renderApp('/chat/models');
    await sectionOf('chat-models', 'models_with_price_and_context');
    expect(document.querySelectorAll('[data-gated]')).toHaveLength(0);
  });

  it('chat-models::axe_has_no_serious_or_critical_violations', async () => {
    const gateway = wire();
    wireModel(model, gateway);
    await signIn(gateway.member);
    const { container } = renderApp('/chat/models');
    await screen.findByText('model-a');
    const result = await axe.run(container, { rules: { 'color-contrast': { enabled: false } } });
    expect(result.violations.filter((v) => v.impact === 'serious' || v.impact === 'critical').map((v) => v.id)).toEqual([]);
  });

  it('moyai::flag_gated_connect_code', async () => {
    await openAs('member', 'moyai');
    const section = await sectionOf('moyai', 'flag_gated_connect_code');
    await within(section).findByText(say('kit.flagOff'));
  });

  it('moyai::allowed', async () => {
    await openAs('member', 'moyai');
    await screen.findByRole('heading', { level: 1, name: say('nav.moyai') });
  });

  it('moyai::denied', async () => {
    wire();
    renderApp('/moyai');
    await waitFor(() => expect(screen.getByTestId('location')).toHaveTextContent(/^\/login/));
  });

  it('moyai::no_license_controls', async () => {
    await openAs('member', 'moyai');
    await sectionOf('moyai', 'flag_gated_connect_code');
    expect(document.querySelectorAll('[data-gated]')).toHaveLength(0);
  });

  it('moyai::axe_has_no_serious_or_critical_violations', async () => {
    const { view } = await openAs('member', 'moyai');
    await sectionOf('moyai', 'flag_gated_connect_code');
    const result = await axe.run(view.container, { rules: { 'color-contrast': { enabled: false } } });
    expect(result.violations.filter((v) => v.impact === 'serious' || v.impact === 'critical').map((v) => v.id)).toEqual([]);
  });

  it('change-password::allowed', async () => {
    await openAs('member', 'change-password');
    await sectionOf('change-password', 'change_password');
  });

  it('change-password::denied', async () => {
    wire();
    renderApp('/change-password');
    await waitFor(() => expect(screen.getByTestId('location')).toHaveTextContent(/^\/login/));
  });

  it('change-password::no_license_controls', async () => {
    const { view } = await openAs('member', 'change-password');
    await sectionOf('change-password', 'change_password');
    expect(view.container.querySelectorAll('[data-gated]')).toHaveLength(0);
  });

  it('change-password::axe_has_no_serious_or_critical_violations', async () => {
    const { view } = await openAs('member', 'change-password');
    await sectionOf('change-password', 'change_password');
    const result = await axe.run(view.container, { rules: { 'color-contrast': { enabled: false } } });
    expect(result.violations.filter((v) => v.impact === 'serious' || v.impact === 'critical').map((v) => v.id)).toEqual([]);
  });

  it('change-password::wrong_current_password_is_refused_by_the_server', async () => {
    const { gateway } = await openAs('member', 'change-password');
    const user = userEvent.setup();
    await user.type(screen.getByLabelText(say('fields.current_password')), 'not-my-password');
    await user.type(screen.getByLabelText(say('fields.new_password')), 'a-new-password-for-the-test-1');
    await user.type(screen.getByLabelText(say('fields.confirm_password')), 'a-new-password-for-the-test-1');
    await user.click(screen.getByRole('button', { name: say('actions.change_password') }));
    await screen.findByRole('alert');
    expect(screen.queryByText(say('pages.change-password.changed'))).toBeNull();
    // The old password still signs in.
    await request('POST', '/auth/v1/logout');
    await signIn(gateway.member);
  });

  it('change-password::two_different_new_passwords_send_nothing', async () => {
    await openAs('member', 'change-password');
    const posts: string[] = [];
    const live = runtime.fetch;
    runtime.fetch = (input, init) => {
      if (init?.method === 'POST') posts.push(String(input));
      return live(input, init);
    };
    const user = userEvent.setup();
    await user.type(screen.getByLabelText(say('fields.current_password')), 'x');
    await user.type(screen.getByLabelText(say('fields.new_password')), 'one-password');
    await user.type(screen.getByLabelText(say('fields.confirm_password')), 'another-password');
    await user.click(screen.getByRole('button', { name: say('actions.change_password') }));
    await screen.findByText(say('pages.change-password.mismatch'));
    expect(posts.filter((url) => url.endsWith('/me/password'))).toEqual([]);
  });

  it('change-password::change_password', async () => {
    // The last case of this file: the password is changed through the page and changed back, so
    // nothing signs in with a different one afterwards.
    const { gateway } = await openAs('org_admin', 'change-password');
    const next = 'a-different-console-test-password-2';
    const user = userEvent.setup();
    await user.type(screen.getByLabelText(say('fields.current_password')), gateway.org_admin.password);
    await user.type(screen.getByLabelText(say('fields.new_password')), next);
    await user.type(screen.getByLabelText(say('fields.confirm_password')), next);
    await user.click(screen.getByRole('button', { name: say('actions.change_password') }));
    await screen.findByText(say('pages.change-password.changed'));
    await signIn({ email: gateway.org_admin.email, password: next });
    await request('POST', '/admin/v1/me/password', {
      body: { current_password: next, new_password: gateway.org_admin.password },
    });
  });
});
