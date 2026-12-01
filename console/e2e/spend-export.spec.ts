import { expect, test } from '@playwright/test';

import { consoleUrl, seed } from './support/gateway';
import { signIn } from './support/login';

test('spend_export_create_progress_and_download', async ({ page }) => {
  await signIn(page, seed().admin);
  await page.goto(consoleUrl('/usage'));
  const section = page.getByRole('region', { name: 'Export with progress' });
  await section.getByLabel('Organization').fill(seed().org_admin.org_id);
  await section.getByRole('button', { name: 'Export' }).click();
  const progress = section.getByRole('status', { name: 'Export progress' });
  await expect(progress).toBeVisible();
  // The export is built in the background: the page follows it until it is done.
  await expect(progress.getByText('succeeded', { exact: true })).toBeVisible({ timeout: 90_000 });
  const id = (await progress.locator('dd').first().textContent()) ?? '';
  const download = page.waitForEvent('download');
  await progress.getByRole('button', { name: 'Download' }).click();
  expect((await download).suggestedFilename()).toBe(`spend-export-${id}.csv.gz`);
});
