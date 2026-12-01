import { expect, test } from '@playwright/test';

import { seed } from './support/gateway';
import { signIn } from './support/login';

test('aria_opens_with_the_shortcut_and_reaches_the_playground_key_route', async ({ page }) => {
  await signIn(page, seed().member);
  const minted = page.waitForResponse((resp) => resp.url().endsWith('/me/playground-keys'));
  await page.keyboard.press('Control+j');
  await expect(page.getByRole('complementary', { name: 'Assistant' })).toBeVisible();
  const resp = await minted;
  expect(resp.status()).toBe(201);
  expect(resp.headers()['cache-control']).toBe('no-store');
});
