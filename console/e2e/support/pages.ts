import { readFileSync } from 'node:fs';

import { expect, test } from '@playwright/test';
import type { Page } from '@playwright/test';

import { consoleUrl, seed } from './gateway';
import type { Credentials } from './gateway';
import { signIn } from './login';

/** One page of `console/pages.json`, the registry the console itself is built from. */
export interface PageEntry {
  id: string;
  path: string;
  group: 'top' | 'dashboard';
  requires: string[];
  gated: string[];
  functions: string[];
}

const consoleRoot = new URL('../../', import.meta.url);

function readJson(relative: string): unknown {
  return JSON.parse(readFileSync(new URL(relative, consoleRoot), 'utf8'));
}

export const registry: readonly PageEntry[] = (readJson('pages.json') as { pages: PageEntry[] }).pages;

const texts = readJson('src/i18n/locales/en.json') as Record<string, string>;

/** The English text the console shows for `key`; a key that does not exist fails the case. */
export function text(key: string): string {
  const found = texts[key];
  if (found === undefined) throw new Error(`the console has no text ${key}`);
  return found;
}

/** The pages made of declared functions, by the batch whose spec exercises them. Pages with a
 * component of their own (chat, playground, change-password, the flag pages), the sign-in and
 * onboarding flows and the MCP callback (it needs a code from the provider) are not in a batch:
 * they have specs of their own. */
export const batches: Readonly<Record<string, readonly string[]>> = {
  top: [
    'chat-api-keys',
    'chat-usage',
    'chat-integrations',
    'chat-logs',
    'chat-credentials',
    'connect',
    'model_hub',
    'model_hub_table',
  ],
  tenancy: [
    'api-keys',
    'access-groups',
    'budgets',
    'organizations',
    'projects',
    'tag-management',
    'teams',
    'users',
  ],
  admin_panel: ['admin-panel'],
  models: [
    'models-and-endpoints',
    'router-settings',
    'cost-tracking',
    'caching',
    'api-reference',
    'transform-request',
  ],
  usage: [
    'home',
    'usage',
    'model-insights',
    'logs',
    'cost-optimization',
    'guardrails-monitor',
    'tool-policies',
    'lens',
  ],
  integrations: ['logging-and-alerts', 'guardrails', 'policies', 'prompts', 'mcp-servers', 'vector-stores'],
  platform: ['agents', 'memory', 'skills', 'workflows', 'search-tools', 'model-hub-table', 'ui-theme'],
};

export function entriesOf(ids: readonly string[]): PageEntry[] {
  return ids.map((id) => {
    const entry = registry.find((page) => page.id === id);
    if (entry === undefined) throw new Error(`pages.json has no page ${id}`);
    return entry;
  });
}

/** Every page of every batch. */
export const batchedEntries: readonly PageEntry[] = entriesOf(Object.values(batches).flat());

/** What the gateway says the signed-in caller may do: the console shows exactly this. */
export interface Caller {
  permissions: ReadonlySet<string>;
  features: Readonly<Record<string, boolean>>;
}

export async function callerOf(page: Page): Promise<Caller> {
  const reply = await page.request.get(`${seed().base_url}/admin/v1/me`);
  expect(reply.status()).toBe(200);
  const me = (await reply.json()) as { permissions?: string[]; features?: Record<string, boolean> };
  return { permissions: new Set(me.permissions ?? []), features: me.features ?? {} };
}

export const mayOpen = (entry: PageEntry, caller: Caller): boolean =>
  entry.requires.every((permission) => caller.permissions.has(permission));

export async function open(page: Page, entry: PageEntry): Promise<void> {
  await page.goto(consoleUrl(entry.path));
  await expect(page.getByRole('main')).toBeVisible();
}

export async function signOut(page: Page): Promise<void> {
  await page.getByRole('button', { name: 'Sign out' }).click();
  await expect(page.getByRole('heading', { name: 'Sign in' })).toBeVisible();
}

/** The signed-in principals of the seeded gateway that have somewhere to land: the platform
 * administrator, the administrator of an organization and a plain member. */
export function callers(): { name: string; credentials: Credentials }[] {
  const seeded = seed();
  return [
    { name: 'admin', credentials: seeded.admin },
    { name: 'org_admin', credentials: seeded.org_admin },
    { name: 'member', credentials: seeded.member },
  ];
}

/** The three states of a page for one caller (OD-9): permitted (its heading and every declared
 * function), refused (the permission notice, no heading, no navigation entry) and, for a feature
 * the license lacks, the locked notice the page shows instead of the control: never one for a
 * feature the license grants. */
export async function expectOutcome(page: Page, entry: PageEntry, caller: Caller): Promise<void> {
  await open(page, entry);
  const label = text(`nav.${entry.id}`);
  const permitted = mayOpen(entry, caller);
  if (permitted) {
    await expect(page.getByRole('heading', { level: 1, name: label, exact: true })).toBeVisible();
    for (const name of entry.functions) {
      const heading = page.getByRole('heading', {
        level: 2,
        name: text(`pages.${entry.id}.${name}`),
        exact: true,
      });
      await expect(heading.first(), `${entry.id}: ${name}`).toBeVisible();
    }
  } else {
    await expect(page.getByRole('alert').filter({ hasText: text('shell.forbidden') })).toBeVisible();
    await expect(page.getByRole('heading', { level: 1, name: label, exact: true })).toHaveCount(0);
  }
  if (entry.group === 'dashboard') {
    const link = page.getByRole('navigation').getByRole('link', { name: label, exact: true });
    if (permitted) await expect(link.first()).toBeVisible();
    else await expect(link).toHaveCount(0);
  }
  for (const feature of entry.gated) {
    const locked = page.locator(`[data-gated="${feature}"]`);
    if (caller.features[feature] === true) {
      await expect(locked, `${entry.id}: ${feature} is licensed`).toHaveCount(0);
    } else if (permitted) {
      const expected = text('kit.licenseLocked').replace('{{feature}}', feature);
      for (const note of await locked.allTextContents()) expect(note).toBe(expected);
    }
  }
}

/** Registers the case of one batch: the platform administrator opens every page of the batch and
 * sees its heading and every function it declares (`three_states_for_every_page` walks the
 * other callers over the same pages). */
export function definePageBatch(batch: string): void {
  const ids = batches[batch];
  if (ids === undefined) throw new Error(`no batch ${batch}`);
  const entries = entriesOf(ids);
  test(`${batch}_pages_show_every_declared_function_to_the_platform_administrator`, async ({ page }) => {
    test.setTimeout(300_000);
    await signIn(page, seed().admin);
    const caller = await callerOf(page);
    for (const entry of entries) await expectOutcome(page, entry, caller);
  });
}
