import { cleanup, screen, waitFor, within } from '@testing-library/react';
import axe from 'axe-core';
import { expect, it } from 'vitest';

import { request, runtime } from '../api/request';
import type { Me } from '../api/client';
import en from '../i18n/locales/en.json';
import registry from '../../pages.json';
import { specs } from '../pages/registry';
import { panelsOf } from '../pages/kit/types';
import type { Panel } from '../pages/kit/types';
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

export const entryOf = (id: string): PageEntry => {
  const entry = (registry.pages as PageEntry[]).find((page) => page.id === id);
  if (entry === undefined) throw new Error(`no page ${id}`);
  return entry;
};

export type Who = 'admin' | 'member' | 'org_admin' | 'anonymous';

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
  await waitFor(() => expect(within(scope).queryByText(say('shell.loading'))).toBeNull());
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
      const state = within(scope).queryAllByRole('table').length + within(scope).queryAllByRole('alert').length;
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
    case 'upload':
      expect(within(scope).queryAllByLabelText(say(`uploads.${panel.path.split('/').pop() ?? ''}`)).length > 0).toBe(
        offered(panel, can, licensed),
      );
  }
}

/** Registers the cases every spec page has: allowed, denied, license, one per function, axe. */
/** `open` is who sees a public page (the catalog opens without a session). */
export function definePageCases(id: string, open: 'session' | 'public' = 'session'): void {
  const reader: Who = open === 'public' ? 'anonymous' : 'admin';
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
    await signIn(anonymous.member);
    const me = (await request<Me>('GET', '/admin/v1/me')).data;
    const can = holds(me);
    const missing = entry.requires.filter((permission) => !can(permission));
    renderApp(entry.path);
    if (missing.length === 0) {
      await screen.findByRole('heading', { level: 1, name: label });
      return;
    }
    await screen.findByRole('navigation');
    expect(screen.queryByRole('link', { name: label })).toBeNull();
    await screen.findByText(say('shell.forbidden'));
    expect(screen.queryByRole('heading', { level: 1, name: label })).toBeNull();
    const probe = Object.values(spec)
      .flatMap((item) => panelsOf(item))
      .find((panel) => (panel.kind === 'list' || panel.kind === 'setting') && pathParams(panel.path).length === 0);
    if (probe !== undefined && (probe.kind === 'list' || probe.kind === 'setting')) {
      const refused = await request('GET', probe.path.split('?')[0] ?? probe.path).catch((error: unknown) => error);
      expect((refused as { status?: number }).status).toBe(403);
    }
  });

  const gated = entry.gated;
  it(gated.length === 0 ? `${id}::no_license_controls` : `${id}::license_required`, async () => {
    if (gated.length === 0) {
      const { view } = await openAs(reader, id);
      await screen.findByRole('heading', { level: 1, name: label });
      await waitFor(() => expect(view.container.querySelectorAll('[data-gated]')).toHaveLength(0));
      return;
    }
    // Unlicensed: every control that would widen a gated setting is withheld and says why.
    const { me } = await openAs(reader, id, {});
    await screen.findByRole('heading', { level: 1, name: label });
    for (const fn of entry.functions) {
      const scope = await sectionOf(id, fn);
      for (const panel of panelsOf(spec[fn])) await expectPanel(scope, panel, holds(me), () => false);
    }
    cleanup();
    // Licensed: the same controls appear for a caller who holds the permission.
    const licensed = Object.fromEntries(gated.map((feature) => [feature, true]));
    const again = await openAs(reader, id, licensed);
    await screen.findByRole('heading', { level: 1, name: label });
    for (const fn of entry.functions) {
      const scope = await sectionOf(id, fn);
      for (const panel of panelsOf(spec[fn])) {
        await expectPanel(scope, panel, holds(again.me), (feature) => licensed[feature] === true);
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
    for (const fn of entry.functions) {
      const scope = await sectionOf(id, fn);
      if (panelsOf(spec[fn]).every((panel) => panel.kind !== 'list' && panel.kind !== 'setting')) continue;
      await settled(scope);
    }
    const result = await axe.run(view.container, { rules: { 'color-contrast': { enabled: false } } });
    const blocking = result.violations.filter((v) => v.impact === 'serious' || v.impact === 'critical');
    expect(blocking.map((v) => v.id)).toEqual([]);
  });
}
