import { expect } from '@playwright/test';
import type { Page } from '@playwright/test';

import { consoleUrl } from './gateway';
import type { Credentials } from './gateway';

/** Counts Content-Security-Policy violations the page reports; read with `violations(page)`. */
export async function watchCsp(page: Page): Promise<void> {
  await page.addInitScript(() => {
    const w = window as unknown as { __csp: string[] };
    w.__csp = [];
    document.addEventListener('securitypolicyviolation', (event) => {
      w.__csp.push(`${event.violatedDirective} ${event.blockedURI}`);
    });
  });
}

export function violations(page: Page): Promise<string[]> {
  return page.evaluate(() => (window as unknown as { __csp?: string[] }).__csp ?? []);
}

/** Signs in through the real login form and waits for the signed-in shell. */
export async function signIn(page: Page, who: Credentials): Promise<void> {
  await page.goto(consoleUrl('/login'));
  await page.getByLabel('Email').fill(who.email);
  await page.getByLabel('Password').fill(who.password);
  await page.getByRole('button', { name: 'Sign in' }).click();
  await expect(page.getByRole('navigation')).toBeVisible();
}
