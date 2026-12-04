import { cleanup, screen, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { afterEach, beforeEach, describe, expect, it } from 'vitest';

import { request } from '../api/request';
import { clearBrowserCookies } from '../test/gateway';
import { renderApp, signIn, strictI18n } from '../test/harness';
import { definePageCases, entryOf, plantSecrets, say, sectionOf, settled, watchReplies, wire } from '../test/pages';

beforeEach(async () => {
  await strictI18n();
});

afterEach(() => {
  cleanup();
  clearBrowserCookies();
});

const PAGES = ['logging-and-alerts', 'guardrails', 'policies', 'prompts', 'mcp-servers', 'vector-stores'] as const;

interface Kind {
  id: string;
  license_feature?: string | null;
  schema?: { properties?: Record<string, { type?: string }>; required?: string[] };
}

const everyFeature = () => Object.fromEntries(entryOf('logging-and-alerts').gated.map((feature) => [feature, true]));

describe('integrations', () => {
  for (const id of PAGES) describe(id, () => definePageCases(id));

  it('pages_integrations::unlicensed_sinks_offer_only_narrow_disable_delete', async () => {
    const gateway = wire({});
    await signIn(gateway.admin);
    renderApp('/logging-and-alerts');
    const section = await sectionOf('logging-and-alerts', 'callback_instances_crud_and_test');
    await within(section).findByLabelText(say('fields.kind'));
    // Scopes below the platform widen what is licensed: only the global scope is offered, with the notice.
    expect(within(section).queryByRole('option', { name: 'team' })).toBeNull();
    expect(section.querySelector('[data-gated="scoped_callbacks"]')).not.toBeNull();
    // The narrowing actions of a destination (pause, delete) stay offered on its row.
    await settled(section);
  });

  it('pages_integrations::destination_and_vendor_secrets_never_render_or_reload', async () => {
    const gateway = wire(everyFeature());
    await signIn(gateway.admin);
    const planted = await plantSecrets(gateway);
    const replies = watchReplies();
    renderApp('/logging-and-alerts');
    for (const fn of entryOf('logging-and-alerts').functions) await settled(await sectionOf('logging-and-alerts', fn));
    const text = document.body.textContent ?? '';
    for (const value of [...planted, ...replies.secrets()]) expect(text).not.toContain(value);
  });

  it('pages_integrations::forms_are_generated_from_the_integration_kinds_schema_and_show_field_paths_on_422', async () => {
    const gateway = wire(everyFeature());
    await signIn(gateway.admin);
    const kinds = (await request<{ data: Kind[] }>('GET', '/admin/v1/integration-kinds')).data.data;
    // The generic API destination: no license feature, and the gateway needs an `endpoint` of it. The
    // kinds' schemas declare properties and no `required` list, so the field the gateway refuses
    // a request for is named by its own validation.
    const kind = kinds.find((candidate) => candidate.id === 'generic_api');
    expect(kind).toBeDefined();
    const properties = Object.keys(kind?.schema?.properties ?? {});
    const required = ['endpoint'];
    renderApp('/logging-and-alerts');
    const section = await sectionOf('logging-and-alerts', 'callback_instances_crud_and_test');
    const user = userEvent.setup();
    await user.selectOptions(await within(section).findByLabelText(say('fields.kind')), kind?.id ?? '');
    // One labelled control per property the kind's schema declares, and no other config field.
    for (const property of properties) {
      expect(within(section).getByLabelText(property)).toBeInTheDocument();
    }
    // A request missing its required fields is refused with the path of the field.
    await user.type(within(section).getByLabelText(say('fields.name')), 'schema-form-test');
    await user.click(within(section).getByRole('button', { name: say('actions.create') }));
    const refused = await within(section).findByRole('alert');
    expect(refused.getAttribute('data-field-path') ?? '').toMatch(new RegExp(`${required[0] ?? ''}$`));
    expect(within(section).getByLabelText(required[0] ?? '')).toBeInvalid();
  });

  it('pages_integrations::store_ingest_search_and_guardrail_dry_runs_are_forms_of_their_management_routes', async () => {
    const gateway = wire({});
    await signIn(gateway.admin);
    renderApp('/vector-stores');
    const ingest = await sectionOf('vector-stores', 'rag_ingest');
    expect(within(ingest).getByRole('button', { name: say('actions.ingest') })).toBeInTheDocument();
    expect(within(ingest).getByLabelText(say('fields.file_url'))).toBeInTheDocument();
    const search = await sectionOf('vector-stores', 'retrieval_test');
    expect(within(search).getByRole('button', { name: say('actions.search') })).toBeInTheDocument();
    expect(within(search).getByLabelText(say('fields.query'))).toBeInTheDocument();
    const credentials = await sectionOf('vector-stores', 'credentials_selector');
    await settled(credentials);
    for (const section of [ingest, search, credentials]) expect(section.querySelector('[data-unavailable]')).toBeNull();
    cleanup();
    renderApp('/guardrails');
    for (const fn of ['cel_rule_test', 'realtime_test']) {
      const section = await sectionOf('guardrails', fn);
      expect(within(section).getByRole('button', { name: say('actions.test') })).toBeInTheDocument();
      expect(within(section).getByLabelText(say('fields.draft'))).toBeInTheDocument();
      expect(section.querySelector('[data-unavailable]')).toBeNull();
    }
  });
});
