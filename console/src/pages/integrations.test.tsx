import { cleanup, screen, within } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it } from 'vitest';

import { clearBrowserCookies } from '../test/gateway';
import { strictI18n } from '../test/harness';
import { definePageCases, openAs, say, sectionOf, settled } from '../test/pages';

beforeEach(async () => {
  await strictI18n();
});

afterEach(() => {
  cleanup();
  clearBrowserCookies();
});

const PAGES = ['logging-and-alerts', 'guardrails', 'policies', 'prompts', 'mcp-servers', 'vector-stores'] as const;

describe('integrations', () => {
  for (const id of PAGES) describe(id, () => definePageCases(id));

  it('pages_integrations::unlicensed_sinks_offer_only_narrow_disable_delete', async () => {
    await openAs('admin', 'logging-and-alerts', {});
    const section = await sectionOf('logging-and-alerts', 'callback_instances_crud_and_test');
    await settled(section);
    // Creating a callback widens what is licensed: no form, a notice naming the feature.
    expect(within(section).queryByRole('button', { name: say('actions.create') })).toBeNull();
    expect(section.querySelector('[data-gated="scoped_callbacks"]')).not.toBeNull();
  });

  it('pages_integrations::destination_and_vendor_secrets_never_render_or_reload', async () => {
    await openAs('admin', 'logging-and-alerts');
    for (const fn of ['callback_instances_crud_and_test', 'ms_teams']) {
      const section = await sectionOf('logging-and-alerts', fn);
      await settled(section);
      // The page shows what the gateway returns, as text columns: a reply field that is a secret
      // would have to be a scalar the gateway chose to send. None of these columns is one.
      for (const header of within(section).queryAllByRole('columnheader')) {
        expect(header.textContent ?? '').not.toMatch(/secret|token|password|credential|webhook|url/i);
      }
    }
    expect(screen.queryByText(/secret/i)).toBeNull();
  });
});
