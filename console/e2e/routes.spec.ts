import { createRequire } from 'node:module';

import { expect, test } from '@playwright/test';
import type { Page } from '@playwright/test';

import { consoleUrl, seed } from './support/gateway';
import { signIn, violations, watchCsp } from './support/login';
import { batchedEntries, callerOf, callers, expectOutcome, signOut } from './support/pages';

/** Every route of the registry a signed-in caller can open without an invitation, a provider
 * redirect or a feature flag: the sign-in, onboarding and callback flows, the flag pages and the
 * pages with a component of their own are covered by their own cases. */
const WALKED = [...new Set([...batchedEntries.map((entry) => entry.path), '/chat', '/chat/models', '/change-password'])];

test('csp_has_zero_violations_on_every_route', async ({ page }) => {
  test.setTimeout(300_000);
  await watchCsp(page);
  await signIn(page, seed().admin);
  const found: string[] = [];
  for (const path of WALKED) {
    await page.goto(consoleUrl(path));
    await expect(page.getByRole('main')).toBeVisible();
    // The report is per document: read it before the next navigation replaces it.
    for (const violation of await violations(page)) found.push(`${path}: ${violation}`);
  }
  expect(found).toEqual([]);
});

test.describe('accessibility the unit environment cannot check', () => {
  // Injecting the checker is an inline script, which the console's CSP forbids by design: this
  // context bypasses it, and the CSP case above runs without the bypass.
  test.use({ bypassCSP: true });

  interface Axe {
    run: (context: unknown, options: unknown) => Promise<{ violations: { id: string }[] }>;
  }

  async function contrastViolations(page: Page): Promise<string[]> {
    await page.addScriptTag({ path: createRequire(import.meta.url).resolve('axe-core') });
    return page.evaluate(async () => {
      const axe = (window as unknown as { axe: Axe }).axe;
      const found = await axe.run(document, { runOnly: ['color-contrast'] });
      return found.violations.map((violation) => violation.id);
    });
  }

  test('color_contrast_and_focus_visibility', async ({ page }) => {
    test.setTimeout(300_000);
    await signIn(page, seed().admin);
    const failing: string[] = [];
    for (const path of WALKED) {
      await page.goto(consoleUrl(path));
      await expect(page.getByRole('main')).toBeVisible();
      for (const id of await contrastViolations(page)) failing.push(`${path}: ${id}`);
    }
    expect(failing).toEqual([]);

    // Every control the keyboard reaches shows where the focus is.
    await page.goto(consoleUrl('/home'));
    await expect(page.getByRole('main')).toBeVisible();
    const unmarked: string[] = [];
    for (let step = 0; step < 25; step += 1) {
      await page.keyboard.press('Tab');
      const state = await page.evaluate(() => {
        const element = document.activeElement;
        if (element === null || element === document.body) return undefined;
        const style = getComputedStyle(element);
        const outlined = style.outlineStyle !== 'none' && Number.parseFloat(style.outlineWidth) > 0;
        const shadowed = style.boxShadow !== 'none';
        return { name: `${element.tagName.toLowerCase()} ${(element.textContent ?? '').trim().slice(0, 40)}`, marked: outlined || shadowed };
      });
      if (state !== undefined && !state.marked) unmarked.push(state.name);
    }
    expect(unmarked).toEqual([]);
  });
});

test('three_states_for_every_page', async ({ page }) => {
  test.setTimeout(900_000);
  for (const who of callers()) {
    await signIn(page, who.credentials);
    const caller = await callerOf(page);
    for (const entry of batchedEntries) await expectOutcome(page, entry, caller);
    await signOut(page);
  }
});
