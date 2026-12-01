import { expect, test } from '@playwright/test';

import { consoleUrl, seed } from './support/gateway';
import { signIn } from './support/login';

const CREATE = 'Create incl service account and agent key';
const ROTATE = 'Rotate claim block unblock revoke';

async function secretShown(page: import('@playwright/test').Page, section: string): Promise<string> {
  const scope = page.getByRole('region', { name: section });
  const notice = scope.getByRole('status', { name: 'Secret shown once' });
  await expect(notice).toBeVisible();
  const secret = (await notice.locator('code').textContent()) ?? '';
  expect(secret.length).toBeGreaterThan(8);
  await notice.getByRole('button', { name: 'I have copied it' }).click();
  await expect(notice).toBeHidden();
  return secret;
}

// A key's owner must be a member of its team: the keys are made by the organization administrator,
// who is one; the platform administrator holds no membership.
test('api_key_create_shows_the_secret_once_and_never_after_reload', async ({ page }) => {
  await signIn(page, seed().org_admin);
  await page.goto(consoleUrl('/api-keys'));
  const section = page.getByRole('region', { name: CREATE });
  await section.getByLabel('Name').fill('e2e-secret-once');
  await section.getByLabel('Team').fill(seed().org_admin.team_id);
  await section.getByLabel('Scopes (comma separated)').fill('inference');
  await section.getByRole('button', { name: 'Create' }).click();
  const secret = await secretShown(page, CREATE);
  await page.reload();
  await expect(page.getByRole('heading', { level: 1, name: 'API keys' })).toBeVisible();
  expect(await page.content()).not.toContain(secret);
});

test('api_key_rotate_shows_the_new_secret_once', async ({ page }) => {
  await signIn(page, seed().org_admin);
  const csrf = (await page.context().cookies()).find((cookie) => cookie.name === 'litellm_csrf');
  const made = await page.request.post(`${seed().base_url}/admin/v1/keys`, {
    data: { team_id: seed().org_admin.team_id, name: 'e2e-rotate', scopes: ['inference'] },
    headers: { 'x-csrf-token': csrf?.value ?? '', 'idempotency-key': `e2e-${Date.now()}` },
  });
  expect(made.status()).toBe(201);
  const keyId = ((await made.json()) as { key_id: string }).key_id;
  await page.goto(consoleUrl('/api-keys'));
  const section = page.getByRole('region', { name: ROTATE });
  await section.getByRole('button', { name: `Rotate ${keyId}` }).click();
  await page.getByRole('button', { name: 'Confirm' }).click();
  const secret = await secretShown(page, ROTATE);
  await page.reload();
  expect(await page.content()).not.toContain(secret);
});
