import type { ReactElement } from 'react';

import type { PageEntry } from '../routes';
import { Chat } from './custom/Chat';
import { ChangePassword } from './custom/ChangePassword';
import { FlagPage } from './custom/FlagPage';
import { ModelList } from './custom/ModelList';
import { Onboarding } from './custom/Onboarding';
import { Playground } from './custom/PlaygroundPage';
import { SpecPage } from './kit/SpecPage';
import type { PageSpec } from './kit/types';
import { adminPanelSpecs } from './specs/adminPanel';
import { integrationSpecs } from './specs/integrations';
import { modelSpecs } from './specs/models';
import { platformSpecs } from './specs/platform';
import { tenancySpecs } from './specs/tenancy';
import { topSpecs } from './specs/top';
import { usageSpecs } from './specs/usage';

/** Every page made of declared functions, by page id. */
export const specs: Readonly<Record<string, PageSpec>> = {
  ...topSpecs,
  ...tenancySpecs,
  ...adminPanelSpecs,
  ...integrationSpecs,
  ...platformSpecs,
  ...modelSpecs,
  ...usageSpecs,
};

const components: Readonly<Record<string, () => ReactElement>> = {
  onboarding: () => <Onboarding />,
  chat: () => <Chat />,
  'chat-models': () => <ModelList />,
  'change-password': () => <ChangePassword />,
  playground: () => <Playground />,
  moyai: () => (
    <FlagPage id="moyai" flag="moyai" fn="flag_gated_connect_code" routes={['/admin/v1/moyai/connect-code']} />
  ),
  telemetry: () => (
    <FlagPage
      id="telemetry"
      flag="telemetry"
      fn="flag_gated_switch_and_report_preview"
      routes={['/admin/v1/telemetry', '/admin/v1/telemetry/report-preview']}
    />
  ),
};

/** Pages that open without a session (an invited person, the public catalog). */
export const publicPageIds: ReadonlySet<string> = new Set(['onboarding', 'model_hub', 'model_hub_table']);

/** The page's element, or undefined when it is not built here (another task owns it). */
export function pageElement(entry: PageEntry): ReactElement | undefined {
  const component = components[entry.id];
  if (component !== undefined) return component();
  const spec = specs[entry.id];
  return spec === undefined ? undefined : <SpecPage entry={entry} spec={spec} />;
}

/** The ids of the pages this module builds, for the tests that walk them. */
export const builtPageIds: readonly string[] = [
  ...new Set([...Object.keys(specs), ...Object.keys(components), 'login']),
];
