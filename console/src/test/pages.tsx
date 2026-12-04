import { cleanup, screen, waitFor, within } from '@testing-library/react';
import axe from 'axe-core';
import { expect, it } from 'vitest';

import { request, runtime } from '../api/request';
import { readCsrfToken } from '../auth/csrf';
import type { Me } from '../api/client';
import en from '../i18n/locales/en.json';
import registry from '../../pages.json';
import { specs } from '../pages/registry';
import { panelsOf } from '../pages/kit/types';
import type { PageSpec, Panel } from '../pages/kit/types';
import { defaultWindow } from '../pages/kit/window';
import { pathParams } from '../pages/kit/write';
import { connectGateway } from './gateway';
import type { Seed } from './gateway';
import { renderApp, signIn } from './harness';
import type { PageEntry } from '../routes';

const messages = en as Record<string, string>;

/** The English text of a key; a key that is not there fails the test, as strict i18n does. */
export function say(key: string): string {
  const text = messages[key];
  if (text === undefined) throw new Error(`missing i18n key: ${key}`);
  return text;
}

/** Values a real gateway holds that no page may ever show: a key secret issued now, the admin's
 * password, and the CSRF token of the session. The key is the seeded member's: a key's owner must
 * be a member of its team, and the administrator holds no membership. */
export async function plantSecrets(gateway: Seed): Promise<string[]> {
  const made = await request<{ secret: string }>('POST', '/admin/v1/keys', {
    body: {
      team_id: gateway.member.team_id,
      name: 'planted-secret',
      scopes: ['inference'],
      owner: { user_id: gateway.member.user_id },
    },
    idempotencyKey: crypto.randomUUID(),
  });
  return [made.data.secret, gateway.admin.password, readCsrfToken() ?? ''].filter((value) => value !== '');
}

const SECRET_KEY = /(secret|password|private_key|api_key|token)$/i;

function secretValues(value: unknown, into: string[]): void {
  if (Array.isArray(value)) {
    for (const item of value) secretValues(item, into);
  } else if (typeof value === 'object' && value !== null) {
    for (const [key, item] of Object.entries(value)) {
      if (typeof item === 'string' && SECRET_KEY.test(key) && item.length >= 8) into.push(item);
      else secretValues(item, into);
    }
  }
}

/** Records every secret-looking string the gateway sends in a JSON reply from now on. */
export function watchReplies(): { secrets: () => string[] } {
  const seen: string[] = [];
  const live = runtime.fetch;
  runtime.fetch = async (input, init) => {
    const resp = await live(input, init);
    if ((resp.headers.get('content-type') ?? '').includes('json')) {
      secretValues(await resp.clone().json().catch(() => null), seen);
    }
    return resp;
  };
  return { secrets: () => seen };
}

export const entryOf = (id: string): PageEntry => {
  const entry = (registry.pages as PageEntry[]).find((page) => page.id === id);
  if (entry === undefined) throw new Error(`no page ${id}`);
  return entry;
};

export type Who = 'admin' | 'member' | 'org_admin' | 'bare' | 'anonymous';

const NOBODY: Me = { caller: 'external', user_id: null, grants: [] };

/** Points the console at the real gateway and, when `features` is given, makes `/admin/v1/me`
 * report those licensed features (the gateway under test reports none). */
export function wire(features?: Record<string, boolean>): Seed {
  const gateway = connectGateway();
  if (features !== undefined) {
    const live = runtime.fetch;
    runtime.fetch = async (input, init) => {
      const resp = await live(input, init);
      if (String(input).endsWith('/admin/v1/me') && resp.ok) {
        const me = (await resp.json()) as object;
        return new Response(JSON.stringify({ ...me, features }), {
          status: 200,
          headers: { 'content-type': 'application/json' },
        });
      }
      return resp;
    };
  }
  return gateway;
}

export async function openAs(who: Who, id: string, features?: Record<string, boolean>) {
  const gateway = wire(features);
  let me = NOBODY;
  if (who !== 'anonymous') {
    await signIn(gateway[who]);
    me = (await request<Me>('GET', '/admin/v1/me')).data;
  }
  const view = renderApp(entryOf(id).path);
  return { gateway, me, view };
}

export function holds(me: Me): (permission: string) => boolean {
  return (permission) => me.permissions?.includes(permission) ?? false;
}

/** The section the heading of function `fn` of page `id` labels. */
export async function sectionOf(id: string, fn: string): Promise<HTMLElement> {
  const heading = await screen.findByRole('heading', { level: 2, name: say(`pages.${id}.${fn}`) });
  const section = heading.closest('section');
  if (section === null) throw new Error(`${id}.${fn} has no section`);
  return section;
}

export async function settled(scope: HTMLElement): Promise<void> {
  await waitFor(() => expect(within(scope).queryAllByText(say('shell.loading'))).toEqual([]));
}

function offered(
  submit: { needs?: string | undefined; widens?: string | undefined },
  can: (permission: string) => boolean,
  licensed: (feature: string) => boolean,
): boolean {
  return (
    (submit.needs === undefined || can(submit.needs)) &&
    (submit.widens === undefined || licensed(submit.widens))
  );
}

/** What one panel shows a caller who holds `can` and has the licensed features `licensed`. */
export async function expectPanel(
  scope: HTMLElement,
  panel: Panel,
  can: (permission: string) => boolean,
  licensed: (feature: string) => boolean,
): Promise<void> {
  const button = (action: string) => within(scope).queryAllByRole('button', { name: say(`actions.${action}`) });
  switch (panel.kind) {
    case 'unavailable':
      expect(within(scope).getAllByText(say('kit.unavailable')).length).toBeGreaterThan(0);
      for (const route of panel.routes) expect(within(scope).getAllByText(route).length).toBeGreaterThan(0);
      return;
    case 'note':
      expect(within(scope).getAllByText(say(panel.text)).length).toBeGreaterThan(0);
      return;
    case 'list': {
      if (pathParams(panel.path).length > 0) {
        expect(button('load').length).toBeGreaterThan(0);
        return;
      }
      await settled(scope);
      // A reply is a table, a document of fields (`dd`), or the failure in words.
      const state =
        within(scope).queryAllByRole('table').length +
        within(scope).queryAllByRole('definition').length +
        within(scope).queryAllByRole('alert').length;
      expect(state).toBeGreaterThan(0);
      if (panel.create !== undefined) {
        const shown = offered(panel.create, can, licensed);
        expect(button('create').length > 0).toBe(shown);
      }
      return;
    }
    case 'form': {
      const shown = offered(panel.submit, can, licensed);
      expect(button(panel.action).length > 0).toBe(shown);
      return;
    }
    case 'setting': {
      if (pathParams(panel.path).length > 0) {
        expect(button('load').length).toBeGreaterThan(0);
        return;
      }
      await settled(scope);
      const writable = offered(panel, can, licensed);
      const saved = button('save').length > 0;
      // A document that failed to read shows its failure, not an editor.
      if (within(scope).queryAllByRole('alert').length === 0) expect(saved).toBe(writable);
      return;
    }
    case 'integration_form':
      return;
    case 'report': {
      if (pathParams(panel.path).length > 0) {
        expect(button('load').length).toBeGreaterThan(0);
        return;
      }
      await settled(scope);
      const state =
        within(scope).queryAllByRole('table').length +
        within(scope).queryAllByRole('definition').length +
        within(scope).queryAllByRole('alert').length;
      expect(state).toBeGreaterThan(0);
      return;
    }
    case 'widget':
      expect(within(scope).getAllByRole('group', { name: say(`widgets.${panel.name}`) }).length).toBeGreaterThan(0);
      return;
    case 'upload':
      expect(within(scope).queryAllByLabelText(say(`uploads.${panel.path.split('/').pop() ?? ''}`)).length > 0).toBe(
        offered(panel, can, licensed),
      );
  }
}

/** Registers the cases every spec page has: allowed, denied, license, one per function, axe. */
/** A control of a spec page that widens a licensed setting, and the function it belongs to. */
interface Widening {
  fn: string;
  panel: Panel;
  feature: string;
}

export function wideningsOf(spec: PageSpec): Widening[] {
  const found: Widening[] = [];
  for (const [fn, entry] of Object.entries(spec)) {
    for (const panel of panelsOf(entry)) {
      let feature: string | undefined;
      if (panel.kind === 'list') feature = panel.create?.widens;
      else if (panel.kind === 'form') feature = panel.submit.widens;
      else if (panel.kind === 'setting' || panel.kind === 'upload') feature = panel.widens;
      else if (panel.kind === 'integration_form') feature = 'scoped_callbacks';
      if (feature !== undefined) found.push({ fn, panel, feature });
    }
  }
  return found;
}

/** The control a widening panel offers is in `scope`. */
function controlPresent(scope: HTMLElement, panel: Panel): boolean {
  const button = (action: string) =>
    within(scope).queryAllByRole('button', { name: say(`actions.${action}`) }).length > 0;
  switch (panel.kind) {
    case 'list':
      return button('create');
    case 'form':
      return button(panel.action);
    case 'setting':
      return button('save');
    case 'upload':
      return within(scope).queryAllByLabelText(say(`uploads.${panel.path.split('/').pop() ?? ''}`)).length > 0;
    case 'integration_form':
      return within(scope).queryAllByRole('option', { name: 'team' }).length > 0;
    default:
      return false;
  }
}

/** Calls to the management API that read or change data: everything but the caller's own
 * identity and its playground key. */
export function dataCalls(urls: readonly string[]): string[] {
  return urls
    .map((url) => new URL(url).pathname)
    .filter((path) => path.startsWith('/admin/v1/') && !path.startsWith('/admin/v1/me'));
}

/** `open` is who sees the page: `session` the administrator, `member` a signed-in member of an
 * organization (a page of the caller's own credentials, which a user without an organization has
 * none of), `public` nobody signed in (the catalog opens without a session). */
export function definePageCases(id: string, open: 'session' | 'member' | 'public' = 'session'): void {
  const reader: Who = open === 'public' ? 'anonymous' : open === 'member' ? 'member' : 'admin';
  const entry = entryOf(id);
  const spec = specs[id];
  if (spec === undefined) throw new Error(`no spec for ${id}`);
  const label = say(`nav.${id}`);

  it(`${id}::allowed`, async () => {
    const { me } = await openAs(reader, id);
    await screen.findByRole('heading', { level: 1, name: label });
    for (const requirement of entry.requires) expect(holds(me)(requirement)).toBe(true);
    for (const fn of entry.functions) await sectionOf(id, fn);
    expect(screen.queryByText(say('shell.forbidden'))).toBeNull();
  });

  it(`${id}::denied`, async () => {
    // Without a session the page is not shown: the router sends the caller to sign in.
    const anonymous = wire();
    renderApp(entry.path);
    if (open === 'public') {
      await screen.findByRole('heading', { level: 1, name: label });
      return;
    }
    await waitFor(() => expect(screen.getByTestId('location')).toHaveTextContent(/^\/login\?return_to=/));
    cleanup();
    if (entry.requires.length === 0) {
      // Nothing to lack: every signed-in caller may open the page, so only the anonymous refusal applies.
      return;
    }
    // A seeded user with no grant holds none of the permissions the page requires.
    await signIn(anonymous.bare);
    const me = (await request<Me>('GET', '/admin/v1/me')).data;
    for (const requirement of entry.requires) expect(holds(me)(requirement)).toBe(false);
    const urls: string[] = [];
    const live = runtime.fetch;
    runtime.fetch = (input, init) => {
      urls.push(String(input));
      return live(input, init);
    };
    renderApp(entry.path);
    await screen.findByRole('navigation');
    expect(screen.queryByRole('link', { name: label })).toBeNull();
    await screen.findByText(say('shell.forbidden'));
    expect(screen.queryByRole('heading', { level: 1, name: label })).toBeNull();
    expect(dataCalls(urls)).toEqual([]);
    // The server refuses the same read whatever the console shows.
    const probe = Object.values(spec)
      .flatMap((item) => panelsOf(item))
      .find(
        (panel) =>
          (panel.kind === 'list' || panel.kind === 'setting' || panel.kind === 'report') &&
          pathParams(panel.path).length === 0,
      );
    if (probe !== undefined && (probe.kind === 'list' || probe.kind === 'setting' || probe.kind === 'report')) {
      runtime.fetch = live;
      // A read over a window is checked after its window is, so the probe names the default one.
      const span = probe.kind === 'setting' || probe.window === undefined ? {} : defaultWindow(probe.window);
      const refused = await request('GET', withWindow(probe.path.split('?')[0] ?? probe.path, span)).catch(
        (error: unknown) => error,
      );
      if (probe.kind === 'list' && !(refused instanceof Error)) {
        // A list answers a caller who sees nothing with an empty page of its visible scope.
        expect(visibleRows((refused as { data: unknown }).data)).toEqual([]);
      } else {
        expect((refused as { status?: number }).status).toBe(403);
      }
    }
  });

  const widenings = wideningsOf(spec);
  const gated = entry.gated;
  it(gated.length === 0 ? `${id}::no_license_controls` : `${id}::license_required`, async () => {
    if (gated.length === 0) {
      // The page has nothing a license widens: no control names a feature, and none is hidden for one.
      expect(widenings).toEqual([]);
      const { view } = await openAs(reader, id);
      await screen.findByRole('heading', { level: 1, name: label });
      for (const fn of entry.functions) await settled(await sectionOf(id, fn));
      expect(view.container.querySelectorAll('[data-gated]')).toHaveLength(0);
      return;
    }
    // pages.json names exactly the features the page's controls widen.
    expect([...new Set(widenings.map((w) => w.feature))].sort()).toEqual([...gated].sort());
    // Unlicensed: each widening control is withheld and says which feature it lacks.
    await openAs(reader, id, {});
    await screen.findByRole('heading', { level: 1, name: label });
    for (const { fn, panel, feature } of widenings) {
      const scope = await sectionOf(id, fn);
      await settled(scope);
      await waitFor(() => expect(scope.querySelector(`[data-gated="${feature}"]`)).not.toBeNull());
      expect(controlPresent(scope, panel)).toBe(false);
    }
    cleanup();
    // Licensed: the notice is gone, and the control is there for a caller who holds its permission.
    const licensed = Object.fromEntries(gated.map((feature) => [feature, true]));
    const again = await openAs(reader, id, licensed);
    await screen.findByRole('heading', { level: 1, name: label });
    for (const { fn, panel, feature } of widenings) {
      const scope = await sectionOf(id, fn);
      await settled(scope);
      expect(scope.querySelector(`[data-gated="${feature}"]`)).toBeNull();
      const needs =
        panel.kind === 'form'
          ? panel.submit.needs
          : panel.kind === 'list'
            ? panel.create?.needs
            : 'needs' in panel
              ? panel.needs
              : undefined;
      const readable = within(scope).queryAllByRole('alert').length === 0;
      // A panel over a path with `{name}` offers its controls once the name is given.
      const reachable = !('path' in panel) || pathParams(panel.path).length === 0;
      if ((needs === undefined || holds(again.me)(needs)) && readable && reachable) {
        await waitFor(() => expect(controlPresent(scope, panel)).toBe(true));
      }
    }
  });

  for (const fn of entry.functions) {
    it(`${id}::${fn}`, async () => {
      const { me } = await openAs(reader, id, Object.fromEntries(gated.map((feature) => [feature, true])));
      const scope = await sectionOf(id, fn);
      const panels = panelsOf(spec[fn]);
      expect(panels.length).toBeGreaterThan(0);
      for (const panel of panels) {
        await expectPanel(scope, panel, holds(me), (feature) => gated.includes(feature));
      }
    });
  }

  it(`${id}::axe_has_no_serious_or_critical_violations`, async () => {
    const { view } = await openAs(reader, id);
    await screen.findByRole('heading', { level: 1, name: label });
    for (const fn of entry.functions) await settled(await sectionOf(id, fn));
    const result = await axe.run(view.container, { rules: { 'color-contrast': { enabled: false } } });
    const blocking = result.violations.filter((v) => v.impact === 'serious' || v.impact === 'critical');
    expect(blocking.map((v) => v.id)).toEqual([]);
  });
}

/** The rows of a list reply (an array, or an object holding them under `items` or `data`);
 * undefined for a reply that is not a list. */
function visibleRows(data: unknown): unknown[] | undefined {
  if (Array.isArray(data)) return data;
  if (typeof data !== 'object' || data === null) return undefined;
  const held = data as { items?: unknown; data?: unknown };
  for (const rows of [held.items, held.data]) if (Array.isArray(rows)) return rows;
  return undefined;
}

function withWindow(path: string, span: Readonly<Record<string, string>>): string {
  const query = new URLSearchParams(span).toString();
  return query === '' ? path : `${path}?${query}`;
}
