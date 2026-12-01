import { useId, useState } from 'react';
import type { FormEvent } from 'react';
import { useTranslation } from 'react-i18next';

import { request } from '../../api/request';
import { Text } from '../../components/Text';
import { Failure } from '../kit/Failure';
import { useLoad } from '../kit/useLoad';

interface Observability {
  value: { trace_url_template: string | null };
}

/** The link to a trace in the reader's own telemetry backend: the gateway's `https` template with
 * the trace id in its `{trace_id}` place. A template that is not `https` makes no link. */
export function traceUrl(template: string, traceId: string): string | undefined {
  if (!template.startsWith('https://') || !template.includes('{trace_id}')) return undefined;
  return template.replaceAll('{trace_id}', encodeURIComponent(traceId));
}

export function TraceLink() {
  const { t } = useTranslation();
  const id = useId();
  const { state } = useLoad(
    async (signal) => (await request<Observability>('GET', '/admin/v1/settings/observability', { signal })).data,
    'observability',
  );
  const [traceId, setTraceId] = useState('');
  const [link, setLink] = useState<string | undefined>(undefined);
  const [refused, setRefused] = useState(false);

  if (state.status === 'loading') return <p role="status">{t('shell.loading')}</p>;
  if (state.status === 'error') return <Failure error={state.error} />;
  const template = state.data.value.trace_url_template;
  if (template === null || template === '') return <p>{t('widgets.trace_link_unset')}</p>;

  function open(event: FormEvent) {
    event.preventDefault();
    const url = template === null ? undefined : traceUrl(template, traceId.trim());
    setLink(url);
    setRefused(url === undefined);
  }

  return (
    <form onSubmit={open} aria-label={t('actions.open_trace')}>
      <label htmlFor={id}>{t('fields.trace_id')}</label>
      <input id={id} type="text" required value={traceId} onChange={(event) => setTraceId(event.target.value)} />
      <button type="submit">{t('actions.open_trace')}</button>
      {refused ? <p role="alert">{t('widgets.trace_link_refused')}</p> : null}
      {link === undefined ? null : (
        <a href={link} target="_blank" rel="noreferrer noopener">
          <Text>{link}</Text>
        </a>
      )}
    </form>
  );
}
