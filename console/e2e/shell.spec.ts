import { createRequire } from 'node:module';

import { expect, test } from '@playwright/test';

import { consoleUrl, seed } from './support/gateway';
import { signIn, violations, watchCsp } from './support/login';

test('cookie_login_sets_csrf_and_survives_reload', async ({ page, context }) => {
  await signIn(page, seed().member);
  const names = (await context.cookies()).map((cookie) => cookie.name);
  expect(names).toContain('litellm_csrf');
  const session = (await context.cookies()).find((cookie) => cookie.name.endsWith('litellm_session'));
  expect(session?.httpOnly).toBe(true);
  await page.reload();
  await expect(page.getByRole('navigation')).toBeVisible();
});

test('session_flow_with_real_cookies', async ({ page, request }) => {
  await signIn(page, seed().member);
  const csrf = (await page.context().cookies()).find((cookie) => cookie.name === 'litellm_csrf');
  const base = seed().base_url;
  const without = await page.request.post(`${base}/admin/v1/me/playground-keys`, {
    data: { team_id: seed().member.team_id },
  });
  expect(without.status()).toBe(403);
  const withToken = await page.request.post(`${base}/admin/v1/me/playground-keys`, {
    data: { team_id: seed().member.team_id },
    headers: { 'x-csrf-token': csrf?.value ?? '' },
  });
  expect(withToken.status()).toBe(201);
  await page.getByRole('button', { name: 'Sign out' }).click();
  await expect(page.getByRole('heading', { name: 'Sign in' })).toBeVisible();
  const anonymous = await request.get(`${base}/admin/v1/me`);
  expect(anonymous.status()).toBe(401);
});

test('csp_violation_count_is_zero', async ({ page }) => {
  await watchCsp(page);
  await signIn(page, seed().member);
  for (const path of ['/chat', '/home', '/api-keys']) {
    await page.goto(consoleUrl(path));
    await expect(page.getByRole('main')).toBeVisible();
  }
  expect(await violations(page)).toEqual([]);
});

test.describe('contrast', () => {
  // Injecting the checker is an inline script, which the console's CSP forbids by design: this
  // one context bypasses it, and the CSP test above runs without the bypass.
  test.use({ bypassCSP: true });

  test('color_contrast_has_no_violations', async ({ page }) => {
    await signIn(page, seed().member);
    await page.addScriptTag({ path: createRequire(import.meta.url).resolve('axe-core') });
    const violating = await page.evaluate(async () => {
      const axe = (window as unknown as { axe: { run: (c: unknown, o: unknown) => Promise<{ violations: { id: string }[] }> } }).axe;
      const found = await axe.run(document, { runOnly: ['color-contrast'] });
      return found.violations.map((violation) => violation.id);
    });
    expect(violating).toEqual([]);
  });
});
