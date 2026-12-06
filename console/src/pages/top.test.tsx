import { cleanup, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import axe from 'axe-core';
import { afterEach, beforeEach, describe, expect, it } from 'vitest';

import { request, runtime } from '../api/request';
import { ApiError } from '../api/errors';
import { browser, rememberPending } from './kit/oauthPending';
import { clearBrowserCookies } from '../test/gateway';
import { FakeModel, wireModel } from '../test/fakeModel';
import { renderApp, signIn, strictI18n } from '../test/harness';
import { dataCalls, definePageCases, entryOf, openAs, say, sectionOf, settled, watchReplies, wire } from '../test/pages';

let model: FakeModel;
const leave = browser.go;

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
  browser.go = leave;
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

/** The seeded gateway has no MCP server, so the list of the servers the caller may see is answered
 * in the route's own shape; every other call is the live one. */
function stubVisibleServers(names: string[]) {
  const live = runtime.fetch;
  runtime.fetch = async (input, init) => {
    if (new URL(String(input)).pathname !== '/admin/v1/me/mcp-servers') return live(input, init);
    const items = names.map((name) => ({
      server_id: `id-${name}`,
      name,
      transport: 'http',
      auth: 'none',
      credential: null,
      missing_variables: [],
    }));
    return new Response(JSON.stringify({ items }), { status: 200, headers: { 'content-type': 'application/json' } });
  };
}

async function ask(user: ReturnType<typeof userEvent.setup>, text: string) {
  await user.type(screen.getByLabelText(say('fields.message')), text);
  await user.click(screen.getByRole('button', { name: say('actions.send') }));
}

/** Switches the public catalog on or off as the administrator, through the hub settings. */
async function setCatalog(on: boolean) {
  await openAs('admin', 'model_hub');
  const held = await request('GET', '/admin/v1/hub-settings').catch(() => undefined);
  await request('PUT', '/admin/v1/hub-settings', {
    body: { public_catalog: on, introduction: 'console catalog intro', useful_links: [] },
    ...(held?.etag === undefined ? {} : { ifMatch: held.etag }),
  });
  cleanup();
}

describe('top', () => {
  for (const id of ['chat-api-keys', 'chat-usage', 'chat-integrations', 'chat-logs', 'chat-credentials']) {
    describe(id, () => definePageCases(id));
  }
  // The credentials are a user's own inside an organization: a user without one has none to show.
  describe('connect', () => definePageCases('connect', 'member'));
  for (const id of ['model_hub', 'model_hub_table']) {
    describe(id, () => definePageCases(id, 'public'));
  }

  it('pages_top::public_catalog_answers_without_a_session_only_while_the_hub_setting_is_on', async () => {
    const refusal = async (path: string): Promise<number | undefined> => {
      const error: unknown = await request('GET', path).then(
        () => undefined,
        (caught: unknown) => caught,
      );
      return error instanceof ApiError ? error.status : undefined;
    };
    await setCatalog(true);
    // Nobody is signed in: the catalog and its info answer anyway, with the lists the route names.
    await openAs('anonymous', 'model_hub');
    const catalog = await request<{ items: unknown[] }>('GET', '/public/model_hub');
    expect(Array.isArray(catalog.data.items)).toBe(true);
    const info = await request<{ introduction: string | null; useful_links: string[] }>('GET', '/public/model_hub/info');
    expect(info.data.introduction).toBe('console catalog intro');
    const section = await sectionOf('model_hub', 'works_without_login_when_enabled');
    await waitFor(() => expect(within(section).queryAllByText(say('shell.loading'))).toEqual([]));
    cleanup();
    // Off, the same routes answer as if they did not exist, and nothing of the catalog leaks.
    await setCatalog(false);
    await openAs('anonymous', 'model_hub');
    expect(await refusal('/public/model_hub')).toBe(404);
    expect(await refusal('/public/model_hub/info')).toBe(404);
  });

  it('pages_top::catalog_cards_read_the_model_agent_mcp_and_skill_hubs_and_no_management_route', async () => {
    await setCatalog(true);
    const hubs = ['/public/model_hub', '/public/agent_hub', '/public/mcp_hub', '/public/skill_hub'];
    const answered = new Map<string, number>();
    const urls: string[] = [];
    wire();
    const live = runtime.fetch;
    runtime.fetch = async (input, init) => {
      const resp = await live(input, init);
      urls.push(String(input));
      answered.set(new URL(String(input)).pathname, resp.status);
      return resp;
    };
    renderApp(entryOf('model_hub').path);
    const section = await sectionOf('model_hub', 'public_catalog_cards');
    await settled(section);
    // Each hub is read without a session; one its own switch turns off answers 404 and shows that
    // failure, one that answers shows its rows.
    for (const hub of hubs) {
      expect(answered.has(hub)).toBe(true);
      if (answered.get(hub) === 200) expect(within(section).getByRole('table', { name: hub })).toBeInTheDocument();
    }
    expect(answered.get('/public/model_hub')).toBe(200);
    expect(dataCalls(urls)).toEqual([]);
    cleanup();
    await setCatalog(false);
  });

  // The `dashboard` page of the old console is the root of its `(dashboard)` route group: it sends
  // a caller without a session to sign in, coming back to the root, and a signed-in caller on.
  it('pages_top::dashboard_root_sends_an_anonymous_caller_to_sign_in_and_a_signed_in_caller_to_its_landing_page', async () => {
    wire();
    renderApp('/');
    await waitFor(() => expect(screen.getByTestId('location')).toHaveTextContent(/^\/login\?return_to=%2F$/));
    cleanup();
    // The administrator holds analytics:read and lands on home; a member does not and lands on chat.
    const gateway = wire();
    await signIn(gateway.admin);
    renderApp('/');
    await waitFor(() => expect(screen.getByTestId('location')).toHaveTextContent(/^\/home$/));
    cleanup();
    await signIn(wire().member);
    renderApp('/');
    await waitFor(() => expect(screen.getByTestId('location')).toHaveTextContent(/^\/chat$/));
  });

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
    // The invitation link is a secret: a masked field, and the form is there without a session.
    const link = within(section).getByLabelText(say('fields.invitation_link'));
    expect(link).toHaveAttribute('type', 'password');
  });

  it('pages_top::accepting_an_invitation_without_a_session_is_refused_and_the_link_stays_out_of_the_page', async () => {
    wire();
    renderApp('/onboarding');
    const section = await sectionOf('onboarding', 'existing_account_accept');
    const link = 'https://example.invalid/onboarding?invite_link=never-shown-0123456789';
    const user = userEvent.setup();
    await user.type(within(section).getByLabelText(say('fields.invitation_link')), link);
    await user.click(within(section).getByRole('button', { name: say('actions.accept_invitation') }));
    // The gateway proves the address by the session cookie: no session, refused.
    await within(section).findByRole('alert');
    expect(document.body.textContent).not.toContain(link);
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

  it('pages_top::provider_connection_replies_carry_no_token_and_the_device_flow_handle_is_never_rendered', async () => {
    // The seeded gateway has no per-user provider credential, so the list, the start and the polls
    // are answered in the gateway's own shapes; the page's handling of the flow handle is checked.
    const handle = 'sealed-flow-handle-0123456789abcdef';
    const route = '/admin/v1/me/provider-connections';
    const gateway = wire();
    await signIn(gateway.member);
    const polls: unknown[] = [];
    const live = runtime.fetch;
    let connected = false;
    runtime.fetch = async (input, init) => {
      const path = new URL(String(input)).pathname;
      const json = (body: unknown) =>
        new Response(JSON.stringify(body), { status: 200, headers: { 'content-type': 'application/json' } });
      if (path === route) {
        return json({
          items: [
            {
              credential_name: 'copilot',
              provider: 'github_copilot',
              connected,
              github_login: connected ? 'octo' : null,
              connected_at: null,
            },
          ],
        });
      }
      if (path === `${route}/copilot/start`) {
        return json({
          user_code: 'ABCD-1234',
          verification_uri: 'https://github.com/login/device',
          expires_in: 900,
          interval: 1,
          flow_handle: handle,
        });
      }
      if (path === `${route}/copilot/poll`) {
        polls.push(JSON.parse(String(init?.body)));
        connected = true;
        return json({ status: 'connected' });
      }
      return live(input, init);
    };
    renderApp('/chat/credentials');
    const section = await sectionOf('chat-credentials', 'list_connections');
    const user = userEvent.setup();
    await user.click(await within(section).findByRole('button', { name: `${say('actions.connect')} copilot` }));
    await within(section).findByText('ABCD-1234');
    expect(document.body.textContent).not.toContain(handle);
    await within(section).findByText('octo', undefined, { timeout: 4000 });
    expect(polls).toEqual([{ flow_handle: handle }]);
    expect(document.body.textContent).not.toContain(handle);
  });

  it('pages_top::provider_connections_list_reads_without_a_secret_in_the_reply', async () => {
    const gateway = wire();
    await signIn(gateway.member);
    const replies = watchReplies();
    renderApp('/chat/credentials');
    const section = await sectionOf('chat-credentials', 'list_connections');
    await within(section).findByRole('table');
    expect(replies.secrets()).toEqual([]);
  });

  it('pages_top::mcp_keys_and_variables_are_typed_into_masked_fields_and_never_shown', async () => {
    await openAs('member', 'connect');
    const section = await sectionOf('connect', 'per_server_oauth_or_byok');
    const typed = 'mcp-key-never-shown-0123456789';
    const input = await within(section).findByLabelText(say('fields.mcp_key'));
    expect(input).toHaveAttribute('type', 'password');
    expect(within(section).getByLabelText(say('fields.values'))).toHaveAttribute('type', 'password');
    const user = userEvent.setup();
    await user.type(within(section).getAllByLabelText(say('fields.server_id'))[0] as HTMLElement, 'no-such-server');
    await user.type(input, typed);
    await user.click(within(section).getByRole('button', { name: say('actions.store_key') }));
    await within(section).findByRole('alert');
    expect(document.body.textContent).not.toContain(typed);
  });

  it('connect::client_config_is_built_from_the_server_list_with_a_key_placeholder_and_never_a_secret', async () => {
    const gateway = wire();
    await signIn(gateway.member);
    stubVisibleServers(['docs', 'my server']);
    const asked: string[] = [];
    const stubbed = runtime.fetch;
    runtime.fetch = async (input, init) => {
      asked.push(new URL(String(input)).pathname);
      return stubbed(input, init);
    };
    renderApp('/connect');
    const section = await sectionOf('connect', 'client_config');
    // The widget's group and its snippet share one label; the snippet is the `pre` that appears once loaded.
    const shown = await waitFor(() => {
      const snippet = within(section).getByLabelText(say('widgets.client_config'), { selector: 'pre' });
      return snippet;
    });
    const config = JSON.parse(shown.textContent ?? '') as {
      mcpServers: Record<string, { url: string; headers: { Authorization: string } }>;
    };
    expect(Object.keys(config.mcpServers)).toEqual(['docs', 'my server']);
    const base = (await request<{ data_plane_base_url: string }>('GET', '/ui/v1/config')).data.data_plane_base_url;
    expect(config.mcpServers['docs']?.url).toBe(`${base}/docs/mcp`);
    expect(config.mcpServers['my server']?.url).toBe(`${base}/my%20server/mcp`);
    for (const server of Object.values(config.mcpServers)) {
      expect(server.headers.Authorization).toBe('Bearer <YOUR_LITELLM_KEY>');
    }
    // No key is minted or read to fill the snippet, and nothing but the placeholder follows Bearer.
    expect(asked.filter((path) => path.includes('playground-keys') || path.endsWith('/keys'))).toEqual([]);
    expect(document.body.textContent).not.toMatch(/Bearer (?!<YOUR_LITELLM_KEY>)\S/);
    expect(document.body.textContent).not.toMatch(/\bsk-[A-Za-z0-9]/);
    const user = userEvent.setup();
    await user.click(within(section).getByRole('button', { name: say('actions.copy') }));
    expect(await navigator.clipboard.readText()).toBe(shown.textContent);
  });

  it('chat::mcp_attach_says_when_no_server_is_visible', async () => {
    await openChat();
    const section = await sectionOf('chat', 'mcp_attach');
    await within(section).findByText(say('pages.chat.mcp_none'));
    expect(within(section).queryByRole('checkbox')).toBeNull();
  });

  // The declared case of the section: the tools of the checked servers are offered and their
  // results go back to the model.
  it('chat::mcp_attach', async () => {
    const { user } = await openChat();
    stubVisibleServers(['docs', 'billing']);
    model.tools = [{ name: 'docs-search', description: 'search the docs', inputSchema: { type: 'object' } }];
    model.replies.push(
      { tool_calls: [{ id: 'call-1', type: 'function', function: { name: 'docs-search', arguments: '{"q":"rust"}' } }] },
      { content: 'found rust docs' },
    );
    cleanup();
    renderApp('/chat');
    await waitFor(() => expect(screen.getByLabelText(say('fields.model'))).toHaveValue('model-a'));
    const section = await sectionOf('chat', 'mcp_attach');
    const boxes = await within(section).findAllByRole('checkbox');
    expect(boxes.map((box) => (box as HTMLInputElement).checked)).toEqual([false, false]);
    await user.click(within(section).getByLabelText('docs'));
    await ask(user, 'look it up');
    await screen.findByText(/found rust docs/);
    const listed = model.seen.filter((entry) => entry.url.startsWith('/mcp-rest/tools/list'));
    expect(listed.map((entry) => entry.mcpServers)).toEqual(['docs']);
    const called = model.seen.filter((entry) => entry.url === '/mcp-rest/tools/call');
    expect(called.map((entry) => [entry.mcpServers, entry.body?.name, entry.body?.arguments])).toEqual([
      ['docs', 'docs-search', { q: 'rust' }],
    ]);
    const [first, second] = model.completions();
    expect(first?.body?.stream).toBe(false);
    expect(first?.body?.tools?.map((tool) => tool.function.name)).toEqual(['docs-search']);
    const sent = second?.body?.messages ?? [];
    const back = sent[sent.length - 1];
    expect([back?.role, back?.tool_call_id, back?.content]).toEqual(['tool', 'call-1', 'result of docs-search']);
    await screen.findByText(/docs-search: result of docs-search/);
    // The tool routes take the playground key as a Bearer and no session cookie.
    for (const entry of [...listed, ...called]) {
      expect(entry.authorization).toMatch(/^Bearer \S+/);
      expect(entry.cookie).toBeUndefined();
    }
  });

  it('chat::mcp_attach_sends_nothing_to_the_tool_routes_while_no_server_is_checked', async () => {
    const { user } = await openChat();
    model.says.push('plain answer');
    await ask(user, 'hello');
    await screen.findByText(/plain answer/);
    expect(model.seen.filter((entry) => entry.url.startsWith('/mcp-rest'))).toEqual([]);
    expect(model.completions()[0]?.body?.stream).toBe(true);
    expect(model.completions()[0]?.body?.tools).toBeUndefined();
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

  it('moyai::not_applicable_notice', async () => {
    const gateway = wire();
    await signIn(gateway.member);
    const asked: string[] = [];
    const live = runtime.fetch;
    runtime.fetch = (input, init) => {
      asked.push(new URL(String(input)).pathname);
      return live(input, init);
    };
    renderApp(entryOf('moyai').path);
    const section = await sectionOf('moyai', 'not_applicable_notice');
    await within(section).findByText(say('kit.notApplicable'));
    // A fixed notice: only the shell's own reads (the public config and the caller) go out.
    expect(asked.filter((path) => path !== '/ui/v1/config' && path !== '/admin/v1/me')).toEqual([]);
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
    await sectionOf('moyai', 'not_applicable_notice');
    expect(document.querySelectorAll('[data-gated]')).toHaveLength(0);
  });

  it('moyai::axe_has_no_serious_or_critical_violations', async () => {
    const { view } = await openAs('member', 'moyai');
    await sectionOf('moyai', 'not_applicable_notice');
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
    await user.type(await screen.findByLabelText(say('fields.current_password')), 'not-my-password');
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
    await user.type(await screen.findByLabelText(say('fields.current_password')), 'x');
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
    await user.type(await screen.findByLabelText(say('fields.current_password')), gateway.org_admin.password);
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

/** Records where the page would send the browser instead of leaving the test document. */
function recordLeaving(): string[] {
  const went: string[] = [];
  browser.go = (url) => went.push(url);
  return went;
}

/** Every value this origin keeps in browser storage, to look for a code or a token in. */
function storedValues(): string[] {
  const values: string[] = [];
  for (const store of [window.sessionStorage, window.localStorage]) {
    for (let at = 0; at < store.length; at++) values.push(store.getItem(store.key(at) ?? '') ?? '');
  }
  return values;
}

const CALLBACK = entryOf('mcp').path;

async function openCallback(query: string) {
  const gateway = wire();
  renderApp(`${CALLBACK}?${query}`);
  await screen.findByRole('heading', { level: 1, name: say('nav.mcp') });
  return gateway;
}

describe('mcp oauth callback', () => {
  it('mcp::allowed', async () => {
    await openCallback('');
    for (const fn of entryOf('mcp').functions) await sectionOf('mcp', fn);
    expect(screen.queryByText(say('shell.forbidden'))).toBeNull();
  });

  // The page opens without a session: a code must never ride a sign-in redirect. Without a started
  // authorization it refuses and forwards nothing.
  it('mcp::denied', async () => {
    const went = recordLeaving();
    await openCallback('code=code-anon&state=state-anon');
    expect(screen.getByTestId('location')).not.toHaveTextContent(/^\/login/);
    const relay = await sectionOf('mcp', 'state_checked_relay_to_gateway_callback');
    await within(relay).findByText(say('pages.mcp.refused_no_pending'));
    expect(went).toEqual([]);
  });

  it('mcp::no_license_controls', async () => {
    wire();
    const { container } = renderApp(CALLBACK);
    await screen.findByRole('heading', { level: 1, name: say('nav.mcp') });
    expect(container.querySelectorAll('[data-gated]')).toHaveLength(0);
    expect(entryOf('mcp').gated).toEqual([]);
  });

  it('mcp::axe_has_no_serious_or_critical_violations', async () => {
    rememberPending('state-axe', '/mcp-servers');
    recordLeaving();
    wire();
    const { container } = renderApp(`${CALLBACK}?error=access_denied&state=state-axe`);
    await screen.findByText(say('pages.mcp.provider_error'));
    const result = await axe.run(container, { rules: { 'color-contrast': { enabled: false } } });
    expect(result.violations.filter((v) => v.impact === 'serious' || v.impact === 'critical').map((v) => v.id)).toEqual([]);
  });

  // Success: the state equals the stored one, the code goes to the gateway's callback and nowhere
  // else, and neither the address, the page nor storage keeps it.
  it('mcp::state_checked_relay_to_gateway_callback', async () => {
    rememberPending('state-ok', '/mcp-servers');
    const went = recordLeaving();
    const gateway = await openCallback('code=code-secret-1&state=state-ok&iss=https%3A%2F%2Fidp.example');
    const relay = await sectionOf('mcp', 'state_checked_relay_to_gateway_callback');
    await within(relay).findByText(say('pages.mcp.forwarded'));
    expect(went).toEqual([`${gateway.base_url}/callback?code=code-secret-1&state=state-ok&iss=https%3A%2F%2Fidp.example`]);
    await waitFor(() => expect(screen.getByTestId('location')).toHaveTextContent(new RegExp(`^${CALLBACK}$`)));
    expect(document.body.textContent).not.toContain('code-secret-1');
    expect(storedValues().join('|')).not.toContain('code-secret-1');
    expect(storedValues().join('|')).not.toContain('state-ok');
  });

  it('pages_top::mcp_callback_without_a_state_forwards_no_code', async () => {
    rememberPending('state-ok', '/mcp-servers');
    const went = recordLeaving();
    await openCallback('code=code-secret-2');
    const relay = await sectionOf('mcp', 'state_checked_relay_to_gateway_callback');
    await within(relay).findByText(say('pages.mcp.refused_missing_state'));
    expect(went).toEqual([]);
    // The stored state is used up: it is gone whatever the outcome.
    expect(storedValues()).toEqual([]);
    await waitFor(() => expect(screen.getByTestId('location')).toHaveTextContent(new RegExp(`^${CALLBACK}$`)));
  });

  it('pages_top::mcp_callback_with_another_state_forwards_no_code', async () => {
    rememberPending('state-ok', '/mcp-servers');
    const went = recordLeaving();
    await openCallback('code=code-secret-3&state=state-forged');
    const relay = await sectionOf('mcp', 'state_checked_relay_to_gateway_callback');
    await within(relay).findByText(say('pages.mcp.refused_state_mismatch'));
    expect(went).toEqual([]);
    expect(storedValues()).toEqual([]);
    cleanup();
    // The right state afterwards is refused as well: a stored state is checked once.
    await openCallback('code=code-secret-3&state=state-ok');
    await within(await sectionOf('mcp', 'state_checked_relay_to_gateway_callback')).findByText(
      say('pages.mcp.refused_no_pending'),
    );
    expect(went).toEqual([]);
  });

  // The provider's own refusal is shown as text and nothing is forwarded.
  it('mcp::provider_error_shown', async () => {
    rememberPending('state-ok', '/mcp-servers');
    const went = recordLeaving();
    await openCallback('error=access_denied&error_description=%3Cb%3Eno%20consent%3C%2Fb%3E&state=state-ok');
    const shown = await sectionOf('mcp', 'provider_error_shown');
    const alert = await within(shown).findByRole('alert');
    expect(alert).toHaveTextContent('access_denied');
    expect(alert).toHaveTextContent('<b>no consent</b>');
    expect(alert.querySelector('b')).toBeNull();
    expect(within(await sectionOf('mcp', 'state_checked_relay_to_gateway_callback')).getByText(say('pages.mcp.nothing_forwarded'))).toBeInTheDocument();
    expect(went).toEqual([]);
    expect(storedValues()).toEqual([]);
  });

  // Neither a `return_to` in the redirect nor a stored one off this console is followed: the code
  // goes only to the gateway's callback, and the way back is a path of this console.
  it('mcp::same_origin_return_only', async () => {
    for (const hostile of ['https://evil.example/x', '//evil.example/x', '/\\evil.example']) {
      rememberPending('state-ok', hostile);
      const went = recordLeaving();
      const gateway = await openCallback('code=code-4&state=state-ok&return_to=https%3A%2F%2Fevil.example%2Fy');
      await screen.findByText(say('pages.mcp.forwarded'));
      expect(went).toEqual([`${gateway.base_url}/callback?code=code-4&state=state-ok`]);
      const back = within(await sectionOf('mcp', 'same_origin_return_only')).getByRole('link', { name: say('pages.mcp.back') });
      expect(back).toHaveAttribute('href', '/mcp-servers');
      cleanup();
    }
    rememberPending('state-ok', '/teams?tab=members');
    recordLeaving();
    await openCallback('code=code-5&state=state-ok');
    const back = within(await sectionOf('mcp', 'same_origin_return_only')).getByRole('link', { name: say('pages.mcp.back') });
    expect(back).toHaveAttribute('href', '/teams?tab=members');
  });

  // The console starts a draft's authorization: it keeps the state of the URL the gateway issued,
  // and the callback forwards the code that comes back with that state. A URL it will not follow
  // (not https, or without a state) starts nothing.
  it('pages_top::draft_authorization_keeps_the_gateway_state_that_the_callback_then_checks', async () => {
    const replies = [
      'http://idp.example/authorize?state=plain-http',
      'https://idp.example/authorize?client_id=c',
      'https://idp.example/authorize?client_id=c&state=state-from-gateway&redirect_uri=x',
    ];
    const asked: unknown[] = [];
    await openAs('admin', 'mcp-servers');
    cleanup();
    const live = runtime.fetch;
    runtime.fetch = async (input, init) => {
      const path = new URL(String(input)).pathname;
      if (path === '/admin/v1/mcp-server-drafts/draft-1/oauth/authorize' && init?.method === 'POST') {
        asked.push(JSON.parse(String(init.body)) as unknown);
        return new Response(JSON.stringify({ authorization_url: replies[asked.length - 1] }), {
          status: 200,
          headers: { 'content-type': 'application/json' },
        });
      }
      return live(input, init);
    };
    const went = recordLeaving();
    renderApp(entryOf('mcp-servers').path);
    const group = await screen.findByRole('group', { name: say('widgets.mcp_draft_oauth') });
    const user = userEvent.setup();
    await user.type(within(group).getByLabelText(say('fields.draft_id')), 'draft-1');
    await user.type(within(group).getByLabelText(say('fields.scopes')), 'read, write');
    const authorize = within(group).getByRole('button', { name: say('actions.authorize') });
    // Not https, then no state: refused, nothing kept, the browser stays.
    for (let refusal = 1; refusal <= 2; refusal++) {
      await user.click(authorize);
      await waitFor(() => expect(asked).toHaveLength(refusal));
      await within(group).findByText(say('widgets.mcp_draft_oauth_unusable_url'));
      expect(storedValues()).toEqual([]);
      expect(went).toEqual([]);
    }
    await user.click(authorize);
    await waitFor(() => expect(went).toEqual([replies[2]]));
    expect(asked[2]).toEqual({ return_to: '/mcp-servers', scopes: ['read', 'write'] });
    cleanup();
    // The provider comes back with the state the widget kept: the code is forwarded.
    const gateway = await openCallback('code=code-6&state=state-from-gateway');
    await screen.findByText(say('pages.mcp.forwarded'));
    expect(went[1]).toBe(`${gateway.base_url}/callback?code=code-6&state=state-from-gateway`);
    expect(storedValues()).toEqual([]);
  });
});
