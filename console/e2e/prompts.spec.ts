import { expect, test } from '@playwright/test';

import { consoleUrl, seed } from './support/gateway';
import { signIn } from './support/login';

const LIST = 'Crud versions environments';

test('prompt_page_offers_create_to_a_writer_only', async ({ page }) => {
  await signIn(page, seed().admin);
  await page.goto(consoleUrl('/prompts'));
  const section = page.getByRole('region', { name: LIST });
  await expect(section.getByRole('button', { name: 'Create' })).toBeVisible();
  await page.getByRole('button', { name: 'Sign out' }).click();
  await signIn(page, seed().member);
  await page.goto(consoleUrl('/prompts'));
  await expect(page.getByRole('heading', { level: 1, name: 'Prompts' })).toBeVisible();
  await expect(page.getByRole('region', { name: LIST }).getByRole('button', { name: 'Create' })).toHaveCount(0);
});
