import { expect, test } from '@playwright/test';

import { consoleUrl, seed } from './support/gateway';
import { signIn } from './support/login';

const SECTION = 'Credentials without payload readback';
const CANARY = 'sk-e2e-credential-canary-424242';

test('credential_create_shows_no_secret_afterwards', async ({ page }) => {
  await signIn(page, seed().admin);
  await page.goto(consoleUrl('/models-and-endpoints'));
  const section = page.getByRole('region', { name: SECTION });
  await section.getByLabel('Name').first().fill('e2e-credential');
  await section.getByLabel('Kind').first().fill('api_key');
  const payload = section.getByLabel('Payload (JSON, never shown again)').first();
  // The payload goes into a masked field.
  await expect(payload).toHaveAttribute('type', 'password');
  await payload.fill(JSON.stringify({ api_key: CANARY }));
  await section.getByRole('button', { name: 'Create' }).click();
  await expect(section.getByRole('cell', { name: 'e2e-credential', exact: true })).toBeVisible();
  // Nothing on the page holds the secret: not the form, not the list, not the reply shown.
  await expect(payload).toHaveValue('');
  expect(await page.content()).not.toContain(CANARY);
  await page.reload();
  const reloaded = page.getByRole('region', { name: SECTION });
  await expect(reloaded.getByRole('cell', { name: 'e2e-credential', exact: true })).toBeVisible();
  expect(await page.content()).not.toContain(CANARY);
  // The gateway does not return it either.
  const listed = await page.request.get(`${seed().base_url}/admin/v1/credentials`);
  expect(listed.status()).toBe(200);
  expect(await listed.text()).not.toContain(CANARY);
});
