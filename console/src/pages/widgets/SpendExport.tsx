import { useEffect, useId, useState } from 'react';
import type { FormEvent } from 'react';
import { useTranslation } from 'react-i18next';

import { request, runtime } from '../../api/request';
import { toApiError } from '../../api/errors';
import { Text } from '../../components/Text';
import { Failure } from '../kit/Failure';
import type { WindowSpec } from '../kit/types';
import { defaultWindow, windowFault } from '../kit/window';
import type { WindowFault } from '../kit/window';

/** Mirrors `ExportView` of `GET /admin/v1/spend/exports/{id}` (feature/p10-spend); replaced by the
 * generated type once that route is in the published document. */
interface ExportView {
  id: string;
  org_id: string | null;
  format: string;
  from: string;
  to: string;
  state: string;
  row_count: number | null;
  byte_count: number | null;
  error_code: string | null;
}

const WINDOW: WindowSpec = { days: 30, maxDays: 366 };
const POLL_MS = 2000;
const WORKING = new Set(['queued', 'running']);

/** Asks for a spend export, shows how far it is, and hands the finished file to the browser. */
export function SpendExport() {
  const { t } = useTranslation();
  const ids = { org: useId(), format: useId(), from: useId(), to: useId() };
  const [values, setValues] = useState<Record<string, string>>({ org_id: '', format: 'csv', ...defaultWindow(WINDOW) });
  const [fault, setFault] = useState<WindowFault | undefined>(undefined);
  const [view, setView] = useState<ExportView | undefined>(undefined);
  const [failure, setFailure] = useState<unknown>(undefined);
  const id = view?.id;
  const working = view !== undefined && WORKING.has(view.state);

  useEffect(() => {
    if (id === undefined || !working) return undefined;
    const timer = setInterval(() => {
      request<ExportView>('GET', `/admin/v1/spend/exports/${encodeURIComponent(id)}`).then(
        (reply) => setView(reply.data),
        (error: unknown) => setFailure(error),
      );
    }, POLL_MS);
    return () => clearInterval(timer);
  }, [id, working]);

  const set = (name: string) => (value: string) => setValues((held) => ({ ...held, [name]: value }));

  async function create(event: FormEvent) {
    event.preventDefault();
    setFailure(undefined);
    const found = windowFault(WINDOW, values);
    setFault(found);
    if (found !== undefined) return;
    try {
      const reply = await request<ExportView>('POST', '/admin/v1/spend/exports', {
        body: {
          org_id: (values['org_id'] ?? '').trim(),
          format: values['format'],
          from: (values['from'] ?? '').trim(),
          to: (values['to'] ?? '').trim(),
        },
        idempotencyKey: crypto.randomUUID(),
      });
      setView(reply.data);
    } catch (error) {
      setFailure(error);
    }
  }

  async function download(done: ExportView) {
    setFailure(undefined);
    try {
      const resp = await runtime.fetch(
        `${runtime.base}/admin/v1/spend/exports/${encodeURIComponent(done.id)}/download`,
        { method: 'GET', credentials: 'same-origin' },
      );
      if (!resp.ok) throw await toApiError(resp);
      const url = URL.createObjectURL(await resp.blob());
      const link = document.createElement('a');
      link.href = url;
      link.download = `spend-export-${done.id}.${done.format === 'parquet' ? 'parquet.gz' : 'csv.gz'}`;
      document.body.append(link);
      link.click();
      link.remove();
      URL.revokeObjectURL(url);
    } catch (error) {
      setFailure(error);
    }
  }

  return (
    <>
      <form onSubmit={(event) => void create(event)} aria-label={t('actions.export')}>
        <label htmlFor={ids.org}>{t('fields.org_id')}</label>
        <input id={ids.org} type="text" required value={values['org_id'] ?? ''} onChange={(e) => set('org_id')(e.target.value)} />
        <label htmlFor={ids.format}>{t('fields.format')}</label>
        <select id={ids.format} value={values['format'] ?? 'csv'} onChange={(e) => set('format')(e.target.value)}>
          <option value="csv">{'csv'}</option>
          <option value="parquet">{'parquet'}</option>
        </select>
        <label htmlFor={ids.from}>{t('fields.from')}</label>
        <input id={ids.from} type="text" required value={values['from'] ?? ''} aria-invalid={fault !== undefined} onChange={(e) => set('from')(e.target.value)} />
        <label htmlFor={ids.to}>{t('fields.to')}</label>
        <input id={ids.to} type="text" required value={values['to'] ?? ''} aria-invalid={fault !== undefined} onChange={(e) => set('to')(e.target.value)} />
        <button type="submit">{t('actions.export')}</button>
        {fault === undefined ? null : (
          <p role="alert">
            {fault === 'long'
              ? t('kit.windowTooLong', { days: WINDOW.maxDays })
              : fault === 'order'
                ? t('kit.windowOrder')
                : t('kit.windowInvalid')}
          </p>
        )}
      </form>
      {failure === undefined ? null : <Failure error={failure} />}
      {view === undefined ? null : (
        <div role="status" aria-label={t('widgets.export_progress')}>
          <dl>
            <dt>{t('fields.id')}</dt>
            <dd>
              <Text>{view.id}</Text>
            </dd>
            <dt>{t('fields.state')}</dt>
            <dd>
              <Text>{view.state}</Text>
            </dd>
            <dt>{t('fields.row_count')}</dt>
            <dd>
              <Text>{view.row_count}</Text>
            </dd>
            <dt>{t('fields.byte_count')}</dt>
            <dd>
              <Text>{view.byte_count}</Text>
            </dd>
            {view.error_code === null ? null : (
              <>
                <dt>{t('fields.error_code')}</dt>
                <dd>
                  <Text>{view.error_code}</Text>
                </dd>
              </>
            )}
          </dl>
          {view.state === 'succeeded' ? (
            <button type="button" onClick={() => void download(view)}>
              {t('actions.download')}
            </button>
          ) : null}
        </div>
      )}
    </>
  );
}
