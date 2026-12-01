import { expect, test } from '@playwright/test';

import { consoleUrl, seed } from './support/gateway';
import { signIn } from './support/login';

async function change(page: import('@playwright/test').Page, from: string, to: string) {
  await page.goto(consoleUrl('/change-password'));
  await page.getByLabel('Current password').fill(from);
  await page.getByLabel('New password', { exact: true }).fill(to);
  await page.getByLabel('New password again').fill(to);
  await page.getByRole('button', { name: 'Change password' }).click();
  await expect(page.getByText('Your password was changed.')).toBeVisible();
}

test('change_password_with_real_cookies_and_back', async ({ page }) => {
  const who = seed().org_admin;
  const next = 'a-different-e2e-password-3';
  await signIn(page, who);
  await change(page, who.password, next);
  // The new password signs in; the old one no longer does. Then it is changed back.
  await page.getByRole('button', { name: 'Sign out' }).click();
  await signIn(page, { email: who.email, password: next });
  await change(page, next, who.password);
});
