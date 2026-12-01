import { defineConfig, devices } from '@playwright/test';

/** The gateway under test is started by the Rust harness (tests/test_suite/suite/console/e2e.rs),
 * which serves `console/dist` from it and hands the seeded principals over in
 * `LITELLM_CONSOLE_SEED`; nothing is started from here. Chromium only. */
export default defineConfig({
  testDir: '.',
  testMatch: '*.spec.ts',
  fullyParallel: false,
  workers: 1,
  retries: 0,
  // A case waits for a real gateway: a request log is written after its flush interval.
  timeout: 120_000,
  expect: { timeout: 15_000 },
  reporter: [['json']],
  use: {
    ...devices['Desktop Chrome'],
    headless: true,
    trace: 'off',
  },
  projects: [{ name: 'chromium', use: { browserName: 'chromium' } }],
});
