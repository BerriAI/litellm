import { cleanup, render, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import { ApiError } from '../api/errors';
import { dataPlaneRequest, request, runtime } from '../api/request';
import { clearBrowserCookies } from '../test/gateway';
import { renderApp, signIn, strictI18n } from '../test/harness';
import { definePageCases, entryOf, openAs, say, sectionOf, settled, wire } from '../test/pages';
import { panelsOf } from './kit/types';
import { defaultWindow, windowFault } from './kit/window';
import { specs } from './registry';
import {
  DEFAULT_PROMPT,
  DEFAULT_SCHEMA,
  DEFAULTS,
  EvaluationSettings,
  readSettings,
  storageKey,
} from './widgets/EvaluationSettings';

beforeEach(async () => {
  await strictI18n();
});

afterEach(() => {
  cleanup();
  clearBrowserCookies();
});

const PAGES = [
  'home',
  'usage',
  'model-insights',
  'logs',
  'cost-optimization',
  'guardrails-monitor',
  'tool-policies',
  'lens',
] as const;

const LOGS = 'request_logs_filter_detail_session_body_permission';

interface LogRow {
  request_id: string;
  body_stored: boolean;
}

/** Records every call the console makes from now on, in order. */
function spy(): string[] {
  const urls: string[] = [];
  const live = runtime.fetch;
  runtime.fetch = (input, init) => {
    urls.push(String(input));
    return live(input, init);
  };
  return urls;
}

/** One row as `GET /admin/v1/request-logs` lists it (the shape of `row_json` in
 * feature/p10-reqlogs). Used where a case needs a reply no seeded gateway would give on demand:
 * rows that stand for several requests, and a second page. */
function logRow(requestId: string, sampled: boolean): Record<string, unknown> {
  return {
    request_id: requestId,
    started_at: new Date().toISOString(),
    outcome: 'success',
    http_status: 200,
    requested_model: 'model-a',
    provider: 'openai',
    route_family: 'chat',
    duration_ms: 12,
    key_prefix: 'abcdefgh',
    session_id: null,
    trace_id: null,
    sample_weight: sampled ? 4 : 1,
    sampled,
  };
}

/** Answers the request log list with `pages`, by the cursor asked for ('' is the first page). */
function stubRequestLogs(pages: Readonly<Record<string, unknown>>): string[] {
  const seen: string[] = [];
  const live = runtime.fetch;
  runtime.fetch = async (input, init) => {
    const url = new URL(String(input));
    if (url.pathname !== '/admin/v1/request-logs') return live(input, init);
    seen.push(url.search);
    return new Response(JSON.stringify(pages[url.searchParams.get('cursor') ?? '']), {
      status: 200,
      headers: { 'content-type': 'application/json' },
    });
  };
  return seen;
}

const logWindow = () => {
  const now = Date.now();
  const query = new URLSearchParams({
    from: new Date(now - 24 * 3600_000).toISOString(),
    to: new Date(now + 3600_000).toISOString(),
  });
  return `/admin/v1/request-logs?${query.toString()}`;
};

describe('usage', () => {
  for (const id of PAGES) describe(id, () => definePageCases(id));

  it('pages_usage::request_body_viewer_requires_the_read_body_permission_and_renders_as_text', async () => {
    const marker = '<script>window.__consolePwned = 1</script>';
    const gateway = wire();
    await signIn(gateway.admin);
    // A policy never written reads as not found: the first write carries no version.
    const current = await request<{ version: number }>('GET', '/admin/v1/settings/request-logging').catch(
      (error: unknown) => (error instanceof ApiError && error.status === 404 ? undefined : Promise.reject(error)),
    );
    await request('PUT', '/admin/v1/settings/request-logging', {
      body: { body_mode: 'all' },
      ...(current?.etag === undefined ? {} : { ifMatch: current.etag }),
    });
    cleanup();
    clearBrowserCookies();
    // A member's request is refused by the gateway (no such model) and its body is kept.
    const member = wire();
    await signIn(member.member);
    const issued = (
      await request<{ secret: string }>('POST', '/admin/v1/me/playground-keys', {
        body: { team_id: member.member.team_id },
        idempotencyKey: crypto.randomUUID(),
      })
    ).data;
    const refuse = () =>
      dataPlaneRequest('POST', `${member.base_url}/v1/chat/completions`, issued.secret, {
        body: { model: 'no-such-model', messages: [{ role: 'user', content: marker }] },
      }).catch((error: unknown) => error);
    expect(((await refuse()) as { status?: number }).status).toBeGreaterThanOrEqual(400);
    cleanup();
    clearBrowserCookies();

    const { me } = await openAs('admin', 'logs');
    const kept: { row?: LogRow } = {};
    // A policy takes effect on the request path at the next refresh of its cache, so a request made
    // right after the write may predate it: the refused request is made again until one is kept.
    await waitFor(
      async () => {
        const page = await request<{ items: LogRow[] }>('GET', logWindow());
        const row = page.data.items.find((item) => item.body_stored);
        if (row === undefined) await refuse();
        expect(row).toBeDefined();
        if (row !== undefined) kept.row = row;
      },
      { timeout: 30_000, interval: 500 },
    );
    const requestId = kept.row?.request_id ?? '';
    expect(me.permissions).toContain('request_logs:read_body');
    cleanup();
    await openAs('admin', 'logs');
    const section = await sectionOf('logs', LOGS);
    const user = userEvent.setup();
    await user.click(await within(section).findByRole('button', { name: `${say('actions.details')} ${requestId}` }));
    await user.click(await within(section).findByRole('button', { name: say('actions.view_body') }));
    const body = await waitFor(() => {
      const found = section.querySelector('pre');
      expect(found).not.toBeNull();
      return found as HTMLElement;
    });
    // The body is text: the markup in it is not markup, and nothing in it ran.
    expect(body.textContent ?? '').toContain(marker);
    expect(body.querySelector('script')).toBeNull();
    expect((window as unknown as { __consolePwned?: number }).__consolePwned).toBeUndefined();

    // An organization administrator reads the request but is not offered its body, and the
    // gateway refuses the same read.
    cleanup();
    clearBrowserCookies();
    await openAs('org_admin', 'logs');
    const orgSection = await sectionOf('logs', LOGS);
    await user.click(await within(orgSection).findByRole('button', { name: `${say('actions.details')} ${requestId}` }));
    await within(orgSection).findByRole('group', { name: say('kit.detail') });
    expect(within(orgSection).queryByRole('button', { name: say('actions.view_body') })).toBeNull();
    const denied = await request('GET', `/admin/v1/request-logs/${requestId}/body`).catch((error: unknown) => error);
    expect((denied as { status?: number }).status).toBe(403);
  });

  it('pages_usage::money_comes_only_from_spend_endpoints', async () => {
    // No request log list names a money column, whatever the gateway sends.
    const moneyColumn = /cost|price|spend|amount/i;
    for (const [fn, entry] of Object.entries(specs['logs'] ?? {})) {
      for (const panel of panelsOf(entry)) {
        if (panel.kind === 'list' && panel.path.includes('request-logs')) {
          expect(panel.columns?.filter((column) => moneyColumn.test(column)), fn).toEqual([]);
        }
      }
    }
    const gateway = wire();
    await signIn(gateway.admin);
    const urls = spy();
    renderApp(entryOf('logs').path);
    const section = await sectionOf('logs', LOGS);
    await settled(section);
    // The page says what cost_display is, reads no spend and shows no money column.
    expect(within(section).getByText(say('logs.cost_display_note'))).toBeInTheDocument();
    expect(urls.some((url) => new URL(url).pathname.startsWith('/admin/v1/spend'))).toBe(false);
    const headers = within(section).queryAllByRole('columnheader').map((header) => header.textContent ?? '');
    expect(headers.filter((header) => moneyColumn.test(header))).toEqual([]);
    cleanup();
    // The usage page reads money from the spend rollups, and shows each amount as it came.
    await openAs('admin', 'usage');
    const usage = await sectionOf('usage', 'cost_models_keys_users_mcp_endpoints_errors_tabs');
    const user = userEvent.setup();
    await user.type(within(usage).getByLabelText(say('fields.scope_type')), 'team');
    await user.type(within(usage).getByLabelText(say('fields.scope_id')), gateway.member.team_id);
    await user.click(within(usage).getAllByRole('button', { name: say('actions.load') })[0] as HTMLElement);
    await within(usage).findByRole('columnheader', { name: 'cost' });
    expect(within(usage).getByRole('columnheader', { name: 'metered_only_cost' })).toBeInTheDocument();
  });

  it('pages_usage::windows_longer_than_the_api_cap_are_blocked_in_the_form', async () => {
    await openAs('admin', 'logs');
    const section = await sectionOf('logs', LOGS);
    await settled(section);
    const urls = spy();
    const user = userEvent.setup();
    const asked = () => urls.filter((url) => new URL(url).pathname === '/admin/v1/request-logs').length;
    const set = async (name: 'from' | 'to', value: string) => {
      const input = within(section).getByLabelText(say(`fields.${name}`));
      await user.clear(input);
      await user.type(input, value);
    };
    const ago = (days: number) => new Date(Date.now() - days * 86_400_000).toISOString();
    await set('from', ago(40));
    await set('to', new Date().toISOString());
    await user.click(within(section).getByRole('button', { name: say('actions.apply_window') }));
    const refusal = say('kit.windowTooLong').replace('{{days}}', '31');
    await within(section).findByText(refusal);
    expect(asked()).toBe(0);
    // A window within the cap is sent.
    await set('from', ago(2));
    await user.click(within(section).getByRole('button', { name: say('actions.apply_window') }));
    await waitFor(() => expect(asked()).toBe(1));
    expect(within(section).queryByText(refusal)).toBeNull();
  });

  it('pages_usage::window_rules_match_the_gateway_caps', () => {
    const days = { days: 7, maxDays: 366, inclusive: true } as const;
    // Both ends count: 2026-01-01 to 2027-01-01 is 366 days, one more is refused.
    expect(windowFault(days, { from: '2026-01-01', to: '2027-01-01' })).toBeUndefined();
    expect(windowFault(days, { from: '2026-01-01', to: '2027-01-02' })).toBe('long');
    expect(windowFault(days, { from: '2026-01-02', to: '2026-01-01' })).toBe('order');
    expect(windowFault(days, { from: 'yesterday', to: '2026-01-01' })).toBe('invalid');
    // Spend reads `[from, to)`: 366 days end the day after the last one counted.
    const spend = { days: 30, maxDays: 366 } as const;
    expect(windowFault(spend, { from: '2026-01-01', to: '2027-01-02' })).toBeUndefined();
    expect(windowFault(spend, { from: '2026-01-01', to: '2027-01-03' })).toBe('long');
    expect(windowFault(spend, { from: '2026-01-01', to: '2026-01-01' })).toBe('order');
    // Request logs take instants, at most 31 days apart.
    const logs = { days: 1, maxDays: 31, timestamps: true } as const;
    expect(windowFault(logs, { from: '2026-01-01T00:00:00Z', to: '2026-02-01T00:00:00Z' })).toBeUndefined();
    expect(windowFault(logs, { from: '2026-01-01T00:00:00Z', to: '2026-02-01T00:00:01Z' })).toBe('long');
    const fresh = defaultWindow(logs, new Date('2026-06-15T12:00:00Z'));
    expect(fresh).toEqual({ from: '2026-06-14T12:00:00.000Z', to: '2026-06-15T12:00:00.000Z' });
    expect(windowFault(logs, fresh)).toBeUndefined();
    expect(defaultWindow(spend, new Date('2026-06-15T12:00:00Z'))).toEqual({ from: '2026-05-17', to: '2026-06-16' });
  });

  it('pages_usage::sampled_rows_show_the_sampled_data_notice', async () => {
    const gateway = wire();
    await signIn(gateway.admin);
    const stubbed = (rows: Record<string, unknown>[]) => stubRequestLogs({ '': { items: rows, next_cursor: null } });
    stubbed([logRow('req_sampled', true)]);
    renderApp(entryOf('logs').path);
    const section = await sectionOf('logs', LOGS);
    await within(section).findByText('req_sampled');
    expect(section.querySelector('[data-notice="sampled"]')?.textContent).toBe(say('logs.sampled_notice'));
    cleanup();
    // Rows that each stand for one request carry no notice.
    stubbed([logRow('req_whole', false)]);
    renderApp(entryOf('logs').path);
    const plain = await sectionOf('logs', LOGS);
    await within(plain).findByText('req_whole');
    expect(plain.querySelector('[data-notice]')).toBeNull();
  });

  it('pages_usage::request_logs_follow_the_cursor', async () => {
    const gateway = wire();
    await signIn(gateway.admin);
    const seen = stubRequestLogs({
      '': { items: [logRow('req_first', false)], next_cursor: 'cursor-1' },
      'cursor-1': { items: [logRow('req_second', false)], next_cursor: null },
    });
    renderApp(entryOf('logs').path);
    const section = await sectionOf('logs', LOGS);
    await within(section).findByText('req_first');
    expect(within(section).queryByText('req_second')).toBeNull();
    const user = userEvent.setup();
    await user.click(within(section).getByRole('button', { name: say('actions.load_more') }));
    await within(section).findByText('req_second');
    expect(within(section).getByText('req_first')).toBeInTheDocument();
    expect(seen.some((search) => search.includes('cursor=cursor-1'))).toBe(true);
    // The last page ends the paging.
    expect(within(section).queryByRole('button', { name: say('actions.load_more') })).toBeNull();
  });

  it('pages_usage::spend_export_shows_its_progress', async () => {
    const opened = await openAs('admin', 'usage');
    const section = await sectionOf('usage', 'export_with_progress');
    const user = userEvent.setup();
    await user.type(within(section).getByLabelText(say('fields.org_id')), opened.gateway.org_admin.org_id);
    await user.click(within(section).getByRole('button', { name: say('actions.export') }));
    const progress = await within(section).findByRole('status', { name: say('widgets.export_progress') });
    await waitFor(() => expect(within(progress).getByText(/^(queued|running|succeeded|failed)$/)).toBeInTheDocument());
    expect(screen.queryByText(say('shell.failed'))).toBeNull();
  });

  it('pages_usage::window_caps_of_each_list_match_its_route', () => {
    // Every window of a list names the caps the gateway enforces for its route.
    const caps = new Map<string, number>([
      ['/admin/v1/request-logs', 31],
      ['/admin/v1/audit-logs', 31],
      ['/admin/v1/analytics/prompt-caching', 31],
      ['/admin/v1/analytics/prompt-caching/leaky-keys', 31],
      ['/admin/v1/spend', 366],
    ]);
    for (const page of PAGES) {
      for (const [fn, entry] of Object.entries(specs[page] ?? {})) {
        for (const panel of panelsOf(entry)) {
          if ((panel.kind !== 'list' && panel.kind !== 'report') || panel.window === undefined) continue;
          const cap = [...caps].find(([route]) => panel.path.split('?')[0]?.startsWith(route) === true)?.[1] ?? 366;
          expect(panel.window.maxDays, `${page}.${fn} ${panel.path}`).toBeLessThanOrEqual(cap);
          expect(panel.window.days, `${page}.${fn}`).toBeLessThanOrEqual(panel.window.maxDays);
        }
      }
    }
  });

  it('pages_usage::router_benchmarks_are_read_from_the_live_route_not_marked_unavailable', () => {
    const panels = panelsOf(specs['cost-optimization']?.['router_benchmarks']);
    expect(panels).toHaveLength(1);
    const panel = panels[0];
    expect(panel?.kind).toBe('report');
    expect(panel?.kind === 'report' ? panel.path : '').toBe('/admin/v1/router-profiles/{id}/benchmarks');
    expect(panel?.kind === 'report' ? panel.filters : []).toEqual(['start_date', 'end_date', 'api_key_id', 'user_id']);
  });

  it('pages_usage::shadow_eval_starts_lists_and_stops_jobs_on_the_live_routes', () => {
    const panels = panelsOf(specs['cost-optimization']?.['shadow_eval']);
    expect(panels).toHaveLength(1);
    const panel = panels[0];
    expect(panel?.kind).toBe('list');
    if (panel?.kind !== 'list') return;
    expect(panel.path).toBe('/admin/v1/shadow-evals');
    expect(panel.create?.method).toBe('POST');
    expect(panel.create?.path).toBe('/admin/v1/shadow-evals');
    expect(panel.create?.fields?.filter((field) => field.required === true).map((field) => field.name)).toEqual(['shadow_percentage']);
    expect(panel.rowActions?.map((action) => [action.key, action.method, action.path, action.confirm])).toEqual([
      ['stop', 'POST', '/admin/v1/shadow-evals/{id}/stop', true],
    ]);
    // No client-side permission: the gateway decides who may start or stop and the console shows its refusal.
    expect(panel.create?.needs).toBeUndefined();
    expect(panel.rowActions?.[0]?.needs).toBeUndefined();
  });

  it('pages_usage::subscription_accounts_show_their_fixed_cost_and_an_org_admin_cannot_write_a_global_account', async () => {
    const gateway = wire();
    await signIn(gateway.admin);
    const made = await request<{ id: string }>('POST', '/admin/v1/subscription-accounts', {
      body: {
        name: 'console-plan',
        provider: 'chatgpt',
        account_id: 'console-acct',
        monthly_fee: '20.00',
        currency: 'EUR',
        billing_period_start: '2026-01-31',
      },
      idempotencyKey: crypto.randomUUID(),
    });
    const usage = await request<{ accounts: { fixed_cost: string; account: { id: string } }[] }>(
      'GET',
      '/admin/v1/subscription-accounts/usage?start_date=2026-02-01&end_date=2026-03-31',
    );
    expect(usage.data.accounts.find((row) => row.account.id === made.data.id)?.fixed_cost).toBe('40.00');
    cleanup();
    clearBrowserCookies();
    await openAs('org_admin', 'usage');
    const section = await sectionOf('usage', 'subscription_accounts');
    await settled(section);
    expect(within(section).queryByText(say('shell.failed'))).toBeNull();
    const refused = await request('POST', '/admin/v1/subscription-accounts', {
      body: {
        name: 'org-admin-global',
        provider: 'chatgpt',
        account_id: 'x',
        monthly_fee: '1',
        billing_period_start: '2026-01-01',
      },
      idempotencyKey: crypto.randomUUID(),
    }).catch((error: unknown) => error);
    expect((refused as { status?: number }).status).toBe(403);
  });
});

describe('guardrail evaluation settings', () => {
  const OWNER = 'user-a';
  const OTHER = 'user-b';

  afterEach(() => {
    vi.restoreAllMocks();
    try {
      window.localStorage.removeItem(storageKey(OWNER));
      window.localStorage.removeItem(storageKey(OTHER));
    } catch {
      // A test that made storage throw has restored it above.
    }
  });

  it('pages_usage::evaluation_settings_is_a_browser_only_widget_with_no_route', () => {
    const panels = panelsOf(specs['guardrails-monitor']?.['evaluation_settings']);
    expect(panels).toEqual([{ kind: 'widget', name: 'evaluation_settings' }]);
  });

  it('pages_usage::evaluation_settings_without_stored_values_show_the_reference_defaults', () => {
    render(<EvaluationSettings owner={OWNER} />);
    expect(screen.getByLabelText(say('widgets.evaluation_settings_prompt'))).toHaveValue(DEFAULT_PROMPT);
    expect(screen.getByLabelText(say('widgets.evaluation_settings_schema'))).toHaveValue(DEFAULT_SCHEMA);
    expect(screen.getByLabelText(say('widgets.evaluation_settings_model'))).toHaveValue('');
  });

  it('pages_usage::evaluation_settings_saved_are_read_back_and_never_reach_the_gateway', async () => {
    const calls = spy();
    const user = userEvent.setup();
    render(<EvaluationSettings owner={OWNER} />);
    const model = screen.getByLabelText(say('widgets.evaluation_settings_model'));
    await user.type(model, 'judge-group');
    await user.click(screen.getByRole('button', { name: say('actions.save') }));
    expect(screen.getByRole('status')).toHaveTextContent(say('widgets.evaluation_settings_saved'));
    expect(readSettings(OWNER)).toEqual({ prompt: DEFAULT_PROMPT, schema: DEFAULT_SCHEMA, model: 'judge-group' });
    cleanup();
    render(<EvaluationSettings owner={OWNER} />);
    expect(screen.getByLabelText(say('widgets.evaluation_settings_model'))).toHaveValue('judge-group');
    expect(calls).toEqual([]);
  });

  it('pages_usage::evaluation_settings_saved_by_one_user_are_not_read_by_another_user_of_the_browser', async () => {
    const user = userEvent.setup();
    render(<EvaluationSettings owner={OWNER} />);
    await user.type(screen.getByLabelText(say('widgets.evaluation_settings_model')), 'judge-group');
    await user.click(screen.getByRole('button', { name: say('actions.save') }));
    expect(window.localStorage.getItem(storageKey(OWNER))).not.toBeNull();
    cleanup();
    expect(readSettings(OTHER)).toEqual(DEFAULTS);
    render(<EvaluationSettings owner={OTHER} />);
    expect(screen.getByLabelText(say('widgets.evaluation_settings_model'))).toHaveValue('');
    expect(window.localStorage.getItem(storageKey(OTHER))).toBeNull();
    expect(readSettings(OWNER).model).toBe('judge-group');
  });

  it('pages_usage::evaluation_settings_reset_prompt_restores_the_default_prompt', async () => {
    const user = userEvent.setup();
    render(<EvaluationSettings owner={OWNER} />);
    const prompt = screen.getByLabelText(say('widgets.evaluation_settings_prompt'));
    await user.clear(prompt);
    await user.type(prompt, 'short');
    await user.click(screen.getByRole('button', { name: say('widgets.evaluation_settings_reset_prompt') }));
    expect(prompt).toHaveValue(DEFAULT_PROMPT);
  });

  it('pages_usage::evaluation_settings_stored_malformed_fall_back_to_defaults_field_by_field', () => {
    window.localStorage.setItem(storageKey(OWNER), 'not json');
    expect(readSettings(OWNER)).toEqual(DEFAULTS);
    window.localStorage.setItem(storageKey(OWNER), JSON.stringify([1, 2]));
    expect(readSettings(OWNER)).toEqual(DEFAULTS);
    window.localStorage.setItem(storageKey(OWNER), JSON.stringify({ prompt: 7, schema: 'kept', model: null }));
    expect(readSettings(OWNER)).toEqual({ prompt: DEFAULT_PROMPT, schema: 'kept', model: '' });
  });

  it('pages_usage::evaluation_settings_with_storage_refused_show_defaults_and_say_the_save_was_refused', async () => {
    vi.spyOn(Storage.prototype, 'getItem').mockImplementation(() => {
      throw new Error('storage disabled');
    });
    vi.spyOn(Storage.prototype, 'setItem').mockImplementation(() => {
      throw new Error('storage disabled');
    });
    const user = userEvent.setup();
    render(<EvaluationSettings owner={OWNER} />);
    expect(screen.getByLabelText(say('widgets.evaluation_settings_prompt'))).toHaveValue(DEFAULT_PROMPT);
    await user.click(screen.getByRole('button', { name: say('actions.save') }));
    expect(screen.getByRole('alert')).toHaveTextContent(say('widgets.evaluation_settings_refused'));
  });
});
