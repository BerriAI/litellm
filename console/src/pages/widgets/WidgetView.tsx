import { useTranslation } from 'react-i18next';

import { useMe } from '../../auth/AuthProvider';
import type { WidgetPanel } from '../kit/types';
import { ApiReference } from './ApiReference';
import { ClientConfig } from './ClientConfig';
import { EvaluationSettings } from './EvaluationSettings';
import { McpDraftOAuth } from './McpDraftOAuth';
import { ProviderConnections } from './ProviderConnections';
import { ReleaseNotes } from './ReleaseNotes';
import { SpendExport } from './SpendExport';
import { TraceLink } from './TraceLink';
import { UiPlugins } from './UiPlugins';
import { TransformRequest } from './TransformRequest';

function Body({ name, owner }: { name: WidgetPanel['name']; owner: string | undefined }) {
  switch (name) {
    case 'spend_export':
      return <SpendExport />;
    case 'api_reference':
      return <ApiReference />;
    case 'transform_request':
      return <TransformRequest />;
    case 'release_notes':
      return <ReleaseNotes />;
    case 'provider_connections':
      return <ProviderConnections />;
    case 'client_config':
      return <ClientConfig />;
    case 'ui_plugins':
      return <UiPlugins />;
    case 'trace_link':
      return <TraceLink />;
    case 'evaluation_settings':
      return owner === undefined ? null : <EvaluationSettings owner={owner} />;
    case 'mcp_draft_oauth':
      return <McpDraftOAuth />;
  }
}

/** A named component of the console inside a page section: a labelled group that shows its body
 * to the caller who holds the permission the widget needs. */
export function WidgetView({ panel }: { panel: WidgetPanel }) {
  const { t } = useTranslation();
  const { can, me } = useMe();
  const owner = me === undefined ? undefined : (me.user_id ?? me.caller);
  const allowed = panel.needs === undefined || can(panel.needs);
  return (
    <div role="group" aria-label={t(`widgets.${panel.name}`)}>
      {allowed ? <Body name={panel.name} owner={owner} /> : null}
    </div>
  );
}
