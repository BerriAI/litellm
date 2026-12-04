import { expect, test } from '@playwright/test';

import { consoleUrl, seed } from './support/gateway';
import { signIn } from './support/login';

interface Adjustment {
  id: string;
  margin: string;
  version: number;
}

test('price_override_and_cost_adjustment_edits_are_written_and_the_adjustment_under_if_match', async ({ page }) => {
  await signIn(page, seed().admin);
  const csrf = (await page.context().cookies()).find((cookie) => cookie.name === 'litellm_csrf')?.value ?? '';
  const base = seed().base_url;
  const headers = { 'x-csrf-token': csrf };
  await page.goto(consoleUrl('/cost-tracking'));

  // A price override: created, then edited through its own form.
  const overrides = page.getByRole('region', { name: 'Price overrides' });
  await overrides.getByLabel('Model name').first().fill('e2e-priced-model');
  await overrides
    .getByLabel('Price fields (JSON)')
    .first()
    .fill('{"input_cost_per_token": 0.000001, "output_cost_per_token": 0.000002}');
  await overrides.getByRole('button', { name: 'Create' }).click();
  await expect(overrides.getByRole('cell', { name: 'e2e-priced-model', exact: true })).toBeVisible();
  const edit = overrides.getByRole('form', { name: 'Edit', exact: true });
  await edit.getByLabel('Model name').fill('e2e-priced-model');
  await edit.getByLabel('Price fields (JSON)').fill('{"output_cost_per_token": 0.000003}');
  await edit.getByRole('button', { name: 'Edit', exact: true }).click();
  await expect
    .poll(async () => {
      const listed = await page.request.get(`${base}/admin/v1/price-overrides`);
      const body = (await listed.json()) as { items: { key: string; price: { output_cost_per_token?: number } }[] };
      return body.items.find((item) => item.key === 'e2e-priced-model')?.price.output_cost_per_token;
    })
    .toBe(0.000003);

  // A cost adjustment: edited under If-Match, the version it was last read at.
  const made = await page.request.post(`${base}/admin/v1/cost-adjustments`, {
    data: { provider: 'openai', margin: '0.10', effective_from: new Date().toISOString() },
    headers,
  });
  expect(made.status()).toBe(201);
  const adjustment = (await made.json()) as Adjustment;
  await page.reload();
  const section = page.getByRole('region', { name: 'Margin and discount' });
  const form = section.getByRole('form', { name: 'Save' });
  await form.getByLabel('Identifier').fill(adjustment.id);
  await form.getByLabel('Margin').fill('0.20');
  const patch = page.waitForRequest((request) => request.method() === 'PATCH' && request.url().endsWith(adjustment.id));
  await form.getByRole('button', { name: 'Save' }).click();
  expect((await patch).headers()['if-match']).toBe(`"${adjustment.version}"`);
  await expect
    .poll(async () => {
      const read = await page.request.get(`${base}/admin/v1/cost-adjustments/${adjustment.id}`);
      return ((await read.json()) as Adjustment).margin;
    })
    .toBe('0.20');
});
