import { cleanup, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { afterEach, beforeEach, describe, expect, it } from 'vitest';

import { runtime } from '../api/request';
import { clearBrowserCookies, connectGateway } from '../test/gateway';
import { FakeModel, wireModel } from '../test/fakeModel';
import { renderApp, signIn, strictI18n } from '../test/harness';
import { definePageCases, entryOf, openAs, say, sectionOf, settled } from '../test/pages';
import { panelsOf } from './kit/types';
import { specs } from './registry';

let model: FakeModel;

beforeEach(async () => {
  await strictI18n();
  model = new FakeModel();
  await model.start();
});

afterEach(async () => {
  cleanup();
  clearBrowserCookies();
  await model.stop();
});

const SPEC_PAGES = ['agents', 'memory', 'skills', 'workflows', 'search-tools', 'model-hub-table', 'ui-theme'] as const;

async function openPlayground() {
  const gateway = connectGateway();
  wireModel(model, gateway);
  // The playground mints a key for the caller's team: the member has one, the administrator none.
  await signIn(gateway.member);
  renderApp('/playground');
  await screen.findByRole('heading', { level: 1, name: say('nav.playground') });
  return userEvent.setup();
}

describe('platform', () => {
  for (const id of SPEC_PAGES) describe(id, () => definePageCases(id));

  it('pages_platform::playground_uses_a_short_lived_key_and_never_the_session_cookie', async () => {
    const user = await openPlayground();
    const group = await screen.findByRole('group', { name: say('pages.playground.left') });
    await waitFor(() => expect(within(group).getByLabelText(say('fields.model'))).toHaveValue('model-a'));
    model.says.push('pong');
    await user.type(within(group).getByLabelText(say('fields.message')), 'ping');
    await user.click(within(group).getByRole('button', { name: say('actions.send') }));
    await within(group).findByText(/pong/);
    for (const call of model.seen) {
      expect(call.cookie).toBeUndefined();
      expect(call.authorization).toMatch(/^Bearer \S+/);
    }
  });

  for (const fn of entryOf('playground').functions) {
    it(`playground::${fn}`, async () => {
      await openPlayground();
      await sectionOf('playground', fn);
    });
  }

  it('playground::allowed', async () => {
    await openPlayground();
    for (const fn of entryOf('playground').functions) await sectionOf('playground', fn);
  });

  it('playground::denied', async () => {
    connectGateway();
    renderApp('/playground');
    await waitFor(() => expect(screen.getByTestId('location')).toHaveTextContent(/^\/login/));
  });

  it('playground::no_license_controls', async () => {
    await openPlayground();
    await sectionOf('playground', entryOf('playground').functions[0] ?? '');
    expect(document.querySelectorAll('[data-gated]')).toHaveLength(0);
  });

  it('playground::axe_has_no_serious_or_critical_violations', async () => {
    await openPlayground();
    const { default: axe } = await import('axe-core');
    await sectionOf('playground', entryOf('playground').functions[0] ?? '');
    const result = await axe.run(document.body, { rules: { 'color-contrast': { enabled: false } } });
    expect(result.violations.filter((v) => v.impact === 'serious' || v.impact === 'critical').map((v) => v.id)).toEqual([]);
  });

  for (const flagged of [
    { id: 'telemetry', fn: 'flag_gated_switch_and_report_preview' },
  ]) {
    it(`${flagged.id}::${flagged.fn}`, async () => {
      await openAs('admin', flagged.id);
      const section = await sectionOf(flagged.id, flagged.fn);
      await within(section).findByText(say('kit.flagOff'));
    });

    it(`${flagged.id}::allowed`, async () => {
      await openAs('admin', flagged.id);
      await screen.findByRole('heading', { level: 1, name: say(`nav.${flagged.id}`) });
    });

    it(`${flagged.id}::denied`, async () => {
      connectGateway();
      renderApp(entryOf(flagged.id).path);
      await waitFor(() => expect(screen.getByTestId('location')).toHaveTextContent(/^\/login/));
    });

    it(`${flagged.id}::no_license_controls`, async () => {
      await openAs('admin', flagged.id);
      await sectionOf(flagged.id, flagged.fn);
      expect(document.querySelectorAll('[data-gated]')).toHaveLength(0);
    });
  }

  it('telemetry::axe_has_no_serious_or_critical_violations', async () => {
    const { view } = await openAs('admin', 'telemetry');
    await sectionOf('telemetry', 'flag_gated_switch_and_report_preview');
    const { default: axe } = await import('axe-core');
    const result = await axe.run(view.container, { rules: { 'color-contrast': { enabled: false } } });
    expect(result.violations.filter((v) => v.impact === 'serious' || v.impact === 'critical').map((v) => v.id)).toEqual([]);
  });

  it('pages_platform::agent_identity_providers_read_the_served_identity_routes', () => {
    const paths = panelsOf(specs['agents']?.['identity_providers']).map((panel) => (panel.kind === 'report' ? panel.path : panel.kind));
    expect(paths).toEqual(['/admin/v1/agents/identity-providers', '/admin/v1/agents/{id}/identity']);
  });

  it('pages_platform::workflows_runs_are_read_from_the_management_route_not_marked_unavailable', async () => {
    await openAs('admin', 'workflows');
    const section = await sectionOf('workflows', 'runs_list_detail_events_messages');
    await settled(section);
    expect(within(section).queryByText(say('kit.unavailable'))).toBeNull();
    expect(within(section).queryAllByRole('table').length).toBeGreaterThan(0);
    // Events and messages of a run are read once the run id is given.
    expect(within(section).getAllByRole('button', { name: say('actions.load') }).length).toBeGreaterThan(0);
  });

  it('pages_platform::guardrails_monitor_compliance_check_is_read_from_the_management_route', async () => {
    await openAs('admin', 'guardrails-monitor');
    const section = await sectionOf('guardrails-monitor', 'compliance_checks');
    expect(within(section).queryByText(say('kit.unavailable'))).toBeNull();
    expect(within(section).getAllByRole('button', { name: say('actions.load') }).length).toBeGreaterThan(0);
  });

  it('pages_platform::telemetry_and_moyai_nav_hidden_unless_flags_are_on', async () => {
    const gateway = connectGateway();
    await signIn(gateway.admin);
    renderApp('/home');
    const nav = await screen.findByRole('navigation');
    await waitFor(() => expect(within(nav).queryAllByRole('link').length).toBeGreaterThan(0));
    expect(within(nav).queryByRole('link', { name: say('nav.telemetry') })).toBeNull();
    expect(within(nav).queryByRole('link', { name: say('nav.moyai') })).toBeNull();
    cleanup();
    const live = runtime.fetch;
    runtime.fetch = async (input, init) => {
      const resp = await live(input, init);
      if (String(input).endsWith('/ui/v1/config') && resp.ok) {
        const config = (await resp.json()) as { features: object };
        return new Response(JSON.stringify({ ...config, features: { telemetry: true, moyai: true } }), {
          status: 200,
          headers: { 'content-type': 'application/json' },
        });
      }
      return resp;
    };
    renderApp('/home');
    const flagged = await screen.findByRole('navigation');
    await within(flagged).findByRole('link', { name: say('nav.telemetry') });
  });

  it('pages_platform::ui_theme_upload_rejects_svg_and_oversize_with_the_server_error_shown', async () => {
    await openAs('admin', 'ui-theme', { ui_customization: true });
    const section = await sectionOf('ui-theme', 'theme_color_logo_favicon');
    const user = userEvent.setup({ applyAccept: false });
    const input = await within(section).findByLabelText(say('uploads.logo'));
    // The settings document of the section may itself have failed to read: only an alert that an
    // upload adds counts.
    await settled(section);
    const before = within(section).queryAllByRole('alert').length;
    const svg = new File(['<svg xmlns="http://www.w3.org/2000/svg"></svg>'], 'logo.svg', { type: 'image/svg+xml' });
    await user.upload(input, svg);
    await waitFor(() => expect(within(section).queryAllByRole('alert').length).toBeGreaterThan(before));
    expect(within(section).queryByText(say('kit.uploaded'))).toBeNull();
    const big = new File([new Uint8Array(600 * 1024)], 'big.png', { type: 'image/png' });
    await user.upload(input, big);
    await waitFor(() => expect(within(section).queryAllByRole('alert').length).toBeGreaterThan(before));
    expect(within(section).queryByText(say('kit.uploaded'))).toBeNull();
  });
});
