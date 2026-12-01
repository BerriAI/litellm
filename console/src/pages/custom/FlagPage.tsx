import { useTranslation } from 'react-i18next';

import { Failure } from '../kit/Failure';
import { PanelView } from '../kit/Panels';
import { useLoad } from '../kit/useLoad';
import { getFullUiConfig } from './uiConfig';

/** A page behind a console feature flag (telemetry, moyai): off unless `/ui/v1/config` says it
 * is on, and then it names the route it needs, which the gateway does not have yet. */
export function FlagPage({ id, flag, fn, routes }: { id: string; flag: string; fn: string; routes: string[] }) {
  const { t } = useTranslation();
  const { state } = useLoad(async () => (await getFullUiConfig()).data, 'config');
  return (
    <>
      <h1>{t(`nav.${id}`)}</h1>
      <section aria-labelledby={`${id}-${fn}`}>
        <h2 id={`${id}-${fn}`}>{t(`pages.${id}.${fn}`)}</h2>
        {state.status === 'loading' ? <p role="status">{t('shell.loading')}</p> : null}
        {state.status === 'error' ? <Failure error={state.error} /> : null}
        {state.status === 'ready' && state.data.features[flag] !== true ? (
          <p>{t('kit.flagOff')}</p>
        ) : null}
        {state.status === 'ready' && state.data.features[flag] === true ? (
          <PanelView panel={{ kind: 'unavailable', routes }} />
        ) : null}
      </section>
    </>
  );
}
