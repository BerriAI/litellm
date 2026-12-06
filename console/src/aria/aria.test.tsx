import { act, cleanup, fireEvent, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import axe from 'axe-core';
import { createServer } from 'node:http';
import type { IncomingMessage, Server } from 'node:http';
import type { AddressInfo } from 'node:net';
import { afterEach, beforeEach, describe, expect, it } from 'vitest';

import { runtime } from '../api/request';
import { clearBrowserCookies, connectGateway } from '../test/gateway';
import type { Seed } from '../test/gateway';
import { renderApp, signIn, strictI18n } from '../test/harness';

interface Seen {
  method: string;
  url: string;
  authorization: string | undefined;
  cookie: string | undefined;
  body: { model?: string; tools?: { function: { name: string } }[] } | undefined;
}

/** A stand-in for the model behind the data plane: it records what reaches it and answers from a
 * script, one reply per completion request. */
class FakeModel {
  readonly seen: Seen[] = [];
  readonly replies: object[] = [];
  models = ['model-a', 'model-b'];
  private server: Server | undefined;
  url = '';

  async start(): Promise<void> {
    this.server = createServer((req, res) => void this.handle(req, res));
    await new Promise<void>((done) => this.server?.listen(0, '127.0.0.1', done));
    this.url = `http://127.0.0.1:${(this.server?.address() as AddressInfo).port}`;
  }

  async stop(): Promise<void> {
    await new Promise<void>((done) => this.server?.close(() => done()));
  }

  private async handle(req: IncomingMessage, res: import('node:http').ServerResponse) {
    const chunks: Buffer[] = [];
    for await (const chunk of req) chunks.push(chunk as Buffer);
    const text = Buffer.concat(chunks).toString('utf8');
    this.seen.push({
      method: req.method ?? '',
      url: req.url ?? '',
      authorization: req.headers.authorization,
      cookie: req.headers.cookie,
      body: text === '' ? undefined : (JSON.parse(text) as Seen['body']),
    });
    res.setHeader('content-type', 'application/json');
    res.setHeader('access-control-allow-origin', '*');
    if (req.url === '/v1/models') {
      res.end(JSON.stringify({ data: this.models.map((id) => ({ id })) }));
      return;
    }
    const reply = this.replies.shift() ?? { choices: [{ message: { content: 'ok' } }] };
    res.end(JSON.stringify(reply));
  }

  say(content: string): void {
    this.replies.push({ choices: [{ message: { content } }] });
  }

  call(name: string, args: object, id = 'call-1'): void {
    this.replies.push({
      choices: [
        {
          message: {
            content: null,
            tool_calls: [
              { id, type: 'function', function: { name, arguments: JSON.stringify(args) } },
            ],
          },
        },
      ],
    });
  }

  completions(): Seen[] {
    return this.seen.filter((entry) => entry.url === '/v1/chat/completions');
  }
}

let model: FakeModel;
let gateway: Seed;
let minted: string[];
let adminCalls: { method: string; path: string; headers: Headers }[];

/** Points the console at the real gateway, but names the fake model as the data plane. The
 * `/me` reply gains the license feature the gateway does not report yet. */
function wire(licensed: boolean): void {
  const live = runtime.fetch;
  runtime.fetch = async (input, init) => {
    const url = String(input);
    const path = url.replace(gateway.base_url, '');
    if (path === '/ui/v1/config') {
      const config = (await (await live(input, init)).json()) as object;
      return new Response(JSON.stringify({ ...config, data_plane_base_url: model.url }), {
        headers: { 'content-type': 'application/json' },
      });
    }
    if (path.startsWith('/admin/v1/')) {
      adminCalls.push({ method: init?.method ?? 'GET', path, headers: new Headers(init?.headers) });
    }
    if (url.startsWith(model.url)) return globalThis.fetch(input, init);
    const resp = await live(input, init);
    if (path === '/admin/v1/me' && resp.ok) {
      const me = (await resp.json()) as object;
      return new Response(
        JSON.stringify({ ...me, features: { console_admin_assistant: licensed } }),
        { status: 200, headers: { 'content-type': 'application/json' } },
      );
    }
    if (path === '/admin/v1/me/playground-keys' && resp.ok) {
      const body = (await resp.clone().json()) as { secret: string };
      minted.push(body.secret);
    }
    return resp;
  };
}

async function openAssistant(user: ReturnType<typeof userEvent.setup>) {
  await screen.findByRole('navigation');
  fireEvent.keyDown(window, { key: 'j', ctrlKey: true });
  await screen.findByRole('complementary', { name: 'Assistant' });
  await waitFor(() => expect(screen.getByLabelText('Model')).toHaveValue('model-a'));
  return user;
}

async function ask(user: ReturnType<typeof userEvent.setup>, text: string) {
  await user.type(screen.getByLabelText('Ask the assistant'), text);
  await user.click(screen.getByRole('button', { name: 'Send' }));
}

const invitation = (seed: Seed) => ({
  org_id: seed.org_admin.org_id,
  team_id: seed.org_admin.team_id,
  email: 'invited-by-aria@example.test',
  role: 'member',
});

async function start(who: 'member' | 'org_admin', licensed: boolean) {
  gateway = connectGateway();
  wire(licensed);
  await signIn(gateway[who]);
  renderApp('/change-password');
  const user = userEvent.setup();
  return openAssistant(user);
}

beforeEach(async () => {
  await strictI18n();
  model = new FakeModel();
  await model.start();
  minted = [];
  adminCalls = [];
  window.localStorage.clear();
});

afterEach(async () => {
  cleanup();
  clearBrowserCookies();
  await model.stop();
});

const invitationPosts = () =>
  adminCalls.filter((call) => call.method === 'POST' && call.path === '/admin/v1/invitations');

describe('aria', () => {
  it('read_only_questions_work_for_every_console_role', async () => {
    for (const who of ['member', 'org_admin'] as const) {
      const user = await start(who, false);
      model.call('get_spend', { group_by: 'model' });
      model.say('Here is the answer.');
      await ask(user, 'what did we spend');
      await screen.findByText('Here is the answer.');
      const read = adminCalls.find((call) => call.path.startsWith('/admin/v1/spend'));
      expect(read?.method).toBe('GET');
      expect(read?.headers.has('x-csrf-token')).toBe(false);
      cleanup();
      model.seen.length = 0;
      adminCalls.length = 0;
    }
  });

  it('mutation_requires_a_confirm_card_and_cancel_executes_nothing', async () => {
    const user = await start('org_admin', true);
    model.call('create_invitation', invitation(gateway));
    model.say('Understood, nothing changed.');
    await ask(user, 'invite someone');
    const card = await screen.findByRole('group', { name: 'Confirm this change' });
    expect(within(card).getByText('create_invitation')).toBeInTheDocument();
    expect(invitationPosts()).toHaveLength(0);
    await user.click(within(card).getByRole('button', { name: 'Cancel' }));
    await screen.findByText('Understood, nothing changed.');
    expect(invitationPosts()).toHaveLength(0);
  });

  it('confirm_executes_exactly_one_admin_call_with_session_and_csrf', async () => {
    // The gateway under test has no invitation mail transport: the call is authorized and audited
    // once, then answers 503 because the link cannot be delivered. The one call is what is checked.
    const user = await start('org_admin', true);
    model.call('create_invitation', invitation(gateway));
    model.say('Invited.');
    await ask(user, 'invite someone');
    const card = await screen.findByRole('group', { name: 'Confirm this change' });
    await user.click(within(card).getByRole('button', { name: 'Run it' }));
    await screen.findByText('Invited.');
    const posts = invitationPosts();
    expect(posts).toHaveLength(1);
    expect(posts[0]?.headers.get('x-csrf-token')).toMatch(/\S+/);
    expect(posts[0]?.headers.get('idempotency-key')).toMatch(/\S+/);
  });

  it('unlicensed_console_admin_assistant_falls_back_to_read_only', async () => {
    const user = await start('org_admin', false);
    expect(screen.getByText(/Read-only/)).toBeInTheDocument();
    model.call('create_invitation', invitation(gateway));
    model.say('I cannot change things.');
    await ask(user, 'invite someone');
    await screen.findByText('I cannot change things.');
    expect(screen.queryByRole('group', { name: 'Confirm this change' })).toBeNull();
    expect(invitationPosts()).toHaveLength(0);
    const offered = model.completions()[0]?.body?.tools?.map((tool) => tool.function.name) ?? [];
    expect(offered).toContain('get_spend');
    expect(offered).not.toContain('create_invitation');
    const refusal = model.completions()[1]?.body as { messages?: { content: string }[] };
    expect(JSON.stringify(refusal.messages)).toContain('refused');
  });

  it('mutation_without_write_permission_is_rejected_by_the_server_and_the_card_shows_the_error', async () => {
    const user = await start('member', true);
    model.call('create_invitation', invitation(gateway));
    model.say('It was refused.');
    await ask(user, 'invite someone');
    const card = await screen.findByRole('group', { name: 'Confirm this change' });
    await user.click(within(card).getByRole('button', { name: 'Run it' }));
    await screen.findByText(/The server refused it/);
    expect(invitationPosts()).toHaveLength(1);
  });

  it('inference_request_carries_the_playground_key_and_no_cookie', async () => {
    const user = await start('member', false);
    model.say('hello');
    await ask(user, 'hi');
    await screen.findByText('hello');
    expect(minted).toHaveLength(1);
    const listed = model.seen.filter((entry) => entry.url === '/v1/models' || entry.url === '/v1/chat/completions');
    expect(listed.length).toBeGreaterThan(0);
    for (const entry of listed) {
      expect(entry.authorization).toBe(`Bearer ${minted[0]}`);
      expect(entry.cookie).toBeUndefined();
    }
  });

  it('playground_key_stays_in_memory_only', async () => {
    const user = await start('member', false);
    model.say('hello');
    await ask(user, 'hi');
    await screen.findByText('hello');
    const secret = minted[0] ?? '';
    expect(secret).not.toBe('');
    const stored = [window.localStorage, window.sessionStorage].map((area) =>
      Object.keys(area).map((key) => `${key}=${area.getItem(key) ?? ''}`).join('\n'),
    );
    for (const text of stored) expect(text).not.toContain(secret);
    expect(document.cookie).not.toContain(secret);
    if ('indexedDB' in window) {
      const names = (await window.indexedDB.databases?.()) ?? [];
      expect(names).toHaveLength(0);
    }
  });

  it('tool_results_and_model_text_render_as_text_not_markup', async () => {
    const user = await start('member', false);
    const hostile = '<img src=x onerror=alert(1)>';
    model.say(hostile);
    await ask(user, 'hi');
    await screen.findByText(hostile);
    expect(document.querySelector('img')).toBeNull();
  });

  it('default_model_comes_from_visible_models_and_can_be_switched', async () => {
    const user = await start('member', false);
    const select = screen.getByLabelText('Model');
    expect(within(select).getAllByRole('option').map((o) => o.textContent)).toEqual(['model-a', 'model-b']);
    await user.selectOptions(select, 'model-b');
    model.say('with b');
    await ask(user, 'hi');
    await screen.findByText('with b');
    expect(model.completions()[0]?.body?.model).toBe('model-b');
  });

  it('shortcut_opens_and_local_disable_is_per_user', async () => {
    const user = await start('member', false);
    expect(screen.getByRole('complementary', { name: 'Assistant' })).toBeInTheDocument();
    fireEvent.keyDown(window, { key: 'j', metaKey: true });
    expect(screen.queryByRole('complementary', { name: 'Assistant' })).toBeNull();
    fireEvent.keyDown(window, { key: 'j', metaKey: true });
    await user.click(await screen.findByRole('button', { name: 'Turn the assistant off for me' }));
    const keys = Object.keys(window.localStorage).filter((key) => key.includes('aria.disabled.'));
    expect(keys).toHaveLength(1);
    expect(keys[0]).not.toMatch(/anonymous$/);
    expect(screen.getByRole('button', { name: 'Turn the assistant on' })).toBeInTheDocument();
  });

  it('axe_has_no_serious_or_critical_violations', async () => {
    await start('member', true);
    const panel = screen.getByRole('complementary', { name: 'Assistant' });
    const result = await act(() =>
      axe.run(panel, { rules: { 'color-contrast': { enabled: false } } }),
    );
    const blocking = result.violations.filter((v) => v.impact === 'serious' || v.impact === 'critical');
    expect(blocking.map((v) => v.id)).toEqual([]);
  });
});
