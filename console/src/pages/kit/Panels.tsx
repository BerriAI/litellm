import { useEffect, useId, useState } from 'react';
import type { FormEvent, ReactNode } from 'react';
import { useTranslation } from 'react-i18next';

import { request, runtime } from '../../api/request';
import { readCsrfToken } from '../../auth/csrf';
import { useMe } from '../../auth/AuthProvider';
import { ConfirmDialog } from '../../components/ConfirmDialog';
import { Text } from '../../components/Text';
import { ApiError, toApiError } from '../../api/errors';
import { Failure } from './Failure';
import { IntegrationForm } from './IntegrationForm';
import { SecretOnce } from './SecretOnce';
import { useLoad } from './useLoad';
import type {
  Field,
  ListPanel,
  Panel,
  ReportPanel,
  RowAction,
  RowDetail,
  SettingPanel,
  Submit,
  UploadPanel,
  WindowSpec,
} from './types';
import { defaultWindow, windowFault } from './window';
import { FieldError, fillPath, pathParams, perform } from './write';
import type { Values } from './write';
import { WidgetView } from '../widgets/WidgetView';

type Row = Record<string, unknown>;

/** Whether the caller is offered a write: it holds the permission it needs, and the licensed
 * feature it would widen is licensed. Narrowing writes (delete, disable) carry no `widens`. */
function useOffered() {
  const { can, licensed } = useMe();
  return (submit: { needs?: string | undefined; widens?: string | undefined }) =>
    (submit.needs === undefined || can(submit.needs)) &&
    (submit.widens === undefined || licensed(submit.widens));
}

/** The notice that a control is withheld for want of a licensed feature. It depends on the license
 * only, so it is shown before the page asks for the path values and whatever the read answers. */
function LicenseNotice({ feature }: { feature: string | undefined }) {
  const { t } = useTranslation();
  const { licensed } = useMe();
  return feature === undefined || licensed(feature) ? null : (
    <p data-gated={feature}>{t('kit.licenseLocked', { feature })}</p>
  );
}

/** `path` with the filled-in query values added to whatever query it already has. */
function withQuery(path: string, query: Values): string {
  const params = new URLSearchParams();
  for (const [name, value] of Object.entries(query)) {
    if (value.trim() !== '') params.set(name, value.trim());
  }
  const encoded = params.toString();
  if (encoded === '') return path;
  return path.includes('?') ? `${path}&${encoded}` : `${path}?${encoded}`;
}

function scalar(value: unknown): string {
  if (value === null || value === undefined) return '';
  if (typeof value === 'object') return JSON.stringify(value);
  return String(value);
}

function isRow(value: unknown): value is Row {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function rowsOf(data: unknown, items: string | undefined): Row[] | undefined {
  if (Array.isArray(data)) return data.filter(isRow);
  if (!isRow(data)) return undefined;
  for (const name of [items, 'items', 'data']) {
    const held = name === undefined ? undefined : data[name];
    if (Array.isArray(held)) return held.filter(isRow);
  }
  return undefined;
}

function columnsOf(rows: readonly Row[], wanted: readonly string[] | undefined): string[] {
  if (wanted !== undefined) return [...wanted];
  const first = rows[0];
  if (first === undefined) return [];
  return Object.entries(first)
    .filter(([, value]) => typeof value !== 'object' || value === null)
    .map(([name]) => name)
    .slice(0, 8);
}

/** A reply that is one document, not a list: each field, shown as text. */
function ReplyDocument({ data }: { data: unknown }) {
  if (!isRow(data)) {
    return (
      <p>
        <Text>{scalar(data)}</Text>
      </p>
    );
  }
  return (
    <dl>
      {Object.entries(data).map(([name, value]) => (
        <div key={name}>
          <dt>
            <Text>{name}</Text>
          </dt>
          <dd>
            <Text>{scalar(value)}</Text>
          </dd>
        </div>
      ))}
    </dl>
  );
}

function FieldInput({
  field,
  value,
  onChange,
  invalid,
}: {
  field: Field;
  value: string;
  onChange: (value: string) => void;
  invalid: boolean;
}) {
  const { t } = useTranslation();
  const id = useId();
  const label = t(`fields.${field.label ?? field.name}`);
  const common = { 'aria-invalid': invalid, required: field.required === true };
  let input: ReactNode;
  switch (field.type ?? 'text') {
    case 'bool':
      input = (
        <input
          id={id}
          type="checkbox"
          aria-invalid={invalid}
          checked={value === 'true'}
          onChange={(event) => onChange(event.target.checked ? 'true' : 'false')}
        />
      );
      break;
    case 'json':
      input = (
        <textarea id={id} value={value} onChange={(event) => onChange(event.target.value)} {...common} />
      );
      break;
    case 'password':
    case 'secret_json':
      input = (
        <input
          id={id}
          type="password"
          autoComplete="new-password"
          value={value}
          onChange={(event) => onChange(event.target.value)}
          {...common}
        />
      );
      break;
    case 'number':
      input = (
        <input id={id} type="number" value={value} onChange={(event) => onChange(event.target.value)} {...common} />
      );
      break;
    default:
      input = (
        <input id={id} type="text" value={value} onChange={(event) => onChange(event.target.value)} {...common} />
      );
  }
  return (
    <div>
      <label htmlFor={id}>{label}</label>
      {input}
      {invalid ? <p role="alert">{t('kit.invalidField', { field: label })}</p> : null}
    </div>
  );
}

/** A write form: its fields, one button, the failure in words, a returned secret shown once. */
export function WriteForm({
  actionKey,
  submit,
  onDone,
  context = {},
}: {
  actionKey: string;
  submit: Submit;
  onDone: () => void;
  /** Path values already chosen (a list's `{id}`): the form does not ask for them again. */
  context?: Readonly<Record<string, string>>;
}) {
  const { t } = useTranslation();
  const [values, setValues] = useState<Values>({});
  const [failure, setFailure] = useState<unknown>(undefined);
  const [invalid, setInvalid] = useState<string | undefined>(undefined);
  const [secret, setSecret] = useState<string | undefined>(undefined);
  const [done, setDone] = useState<unknown>(undefined);
  const [busy, setBusy] = useState(false);

  async function run(event: FormEvent) {
    event.preventDefault();
    setFailure(undefined);
    setInvalid(undefined);
    setBusy(true);
    try {
      const outcome = await perform(submit, values, context);
      setSecret(outcome.secret);
      setDone(outcome.secret === undefined ? outcome.data : undefined);
      setValues({});
      onDone();
    } catch (error) {
      if (error instanceof FieldError) setInvalid(error.field);
      else setFailure(error);
    } finally {
      setBusy(false);
    }
  }

  return (
    <form onSubmit={(event) => void run(event)} aria-label={t(`actions.${actionKey}`)}>
      {(submit.fields ?? []).filter((field) => !(field.name in context)).map((field) => (
        <FieldInput
          key={field.name}
          field={field}
          value={values[field.name] ?? ''}
          onChange={(value) => setValues((held) => ({ ...held, [field.name]: value }))}
          invalid={invalid === field.name}
        />
      ))}
      <button type="submit" disabled={busy}>
        {t(`actions.${actionKey}`)}
      </button>
      {failure === undefined ? null : <Failure error={failure} />}
      {secret === undefined ? null : (
        <SecretOnce secret={secret} onDismiss={() => setSecret(undefined)} />
      )}
      {done === undefined || done === null || done === '' ? null : <ReplyDocument data={done} />}
    </form>
  );
}

function RowButton({
  action,
  row,
  idField,
  context,
  onDone,
  onSecret,
}: {
  action: RowAction;
  row: Row;
  idField: string;
  context: Readonly<Record<string, string>>;
  onDone: () => void;
  onSecret: (secret: string) => void;
}) {
  const { t } = useTranslation();
  const [asking, setAsking] = useState(false);
  const [failure, setFailure] = useState<unknown>(undefined);
  const id = scalar(row[idField]);
  const label = t(`actions.${action.key}`);

  async function run() {
    setAsking(false);
    setFailure(undefined);
    try {
      const outcome = await perform(action, {}, { ...context, ...row });
      if (outcome.secret !== undefined) onSecret(outcome.secret);
      onDone();
    } catch (error) {
      setFailure(error);
    }
  }

  return (
    <>
      <button
        type="button"
        aria-label={`${label} ${id}`}
        onClick={() => (action.confirm === true ? setAsking(true) : void run())}
      >
        {label}
      </button>
      <ConfirmDialog
        open={asking}
        title={label}
        message={t('kit.confirmRow', { id })}
        confirmLabel={t('dialog.confirm')}
        cancelLabel={t('dialog.cancel')}
        onConfirm={() => void run()}
        onCancel={() => setAsking(false)}
      />
      {failure === undefined ? null : <Failure error={failure} />}
    </>
  );
}

/** Asks for the `{name}` segments of `path` before showing what is read or written there. */
function ParamGate({
  path,
  children,
}: {
  path: string;
  children: (context: Values) => ReactNode;
}) {
  const { t } = useTranslation();
  const names = pathParams(path);
  const [typed, setTyped] = useState<Values>({});
  const [chosen, setChosen] = useState<Values | undefined>(names.length === 0 ? {} : undefined);
  if (chosen !== undefined) return <>{children(chosen)}</>;
  return (
    <form
      aria-label={t('actions.load')}
      onSubmit={(event) => {
        event.preventDefault();
        if (names.every((name) => (typed[name] ?? '').trim() !== '')) setChosen(typed);
      }}
    >
      {names.map((name) => (
        <FieldInput
          key={name}
          field={{ name, required: true }}
          value={typed[name] ?? ''}
          onChange={(value) => setTyped((held) => ({ ...held, [name]: value }))}
          invalid={false}
        />
      ))}
      <button type="submit">{t('actions.load')}</button>
    </form>
  );
}

/** The `from` and `to` of a window, prefilled; a window the gateway would refuse is refused here,
 * and nothing is sent. */
function WindowBar({
  spec,
  applied,
  onApply,
}: {
  spec: WindowSpec;
  applied: Values;
  onApply: (values: Values) => void;
}) {
  const { t } = useTranslation();
  const [draft, setDraft] = useState<Values>(applied);
  const [fault, setFault] = useState<ReturnType<typeof windowFault>>(undefined);
  return (
    <form
      aria-label={t('kit.window')}
      onSubmit={(event) => {
        event.preventDefault();
        const found = windowFault(spec, draft);
        setFault(found);
        if (found === undefined) {
          onApply({ from: (draft['from'] ?? '').trim(), to: (draft['to'] ?? '').trim() });
        }
      }}
    >
      {(['from', 'to'] as const).map((name) => (
        <FieldInput
          key={name}
          field={{ name }}
          value={draft[name] ?? ''}
          onChange={(value) => setDraft((held) => ({ ...held, [name]: value }))}
          invalid={fault !== undefined}
        />
      ))}
      <button type="submit">{t('actions.apply_window')}</button>
      {fault === undefined ? null : (
        <p role="alert">
          {fault === 'long'
            ? t('kit.windowTooLong', { days: spec.maxDays })
            : fault === 'order'
              ? t('kit.windowOrder')
              : t('kit.windowInvalid')}
        </p>
      )}
    </form>
  );
}

/** The query parameters a reader may set, sent only when filled in. */
function FilterBar({ names, onApply }: { names: readonly string[]; onApply: (values: Values) => void }) {
  const { t } = useTranslation();
  const [draft, setDraft] = useState<Values>({});
  if (names.length === 0) return null;
  return (
    <form
      role="search"
      aria-label={t('kit.filter')}
      onSubmit={(event) => {
        event.preventDefault();
        onApply(draft);
      }}
    >
      {names.map((name) => (
        <FieldInput
          key={name}
          field={{ name }}
          value={draft[name] ?? ''}
          onChange={(value) => setDraft((held) => ({ ...held, [name]: value }))}
          invalid={false}
        />
      ))}
      <button type="submit">{t('actions.filter')}</button>
    </form>
  );
}

function RowsTable({
  caption,
  rows,
  columns,
  idField,
  withActions,
  renderActions,
}: {
  caption: string;
  rows: readonly Row[];
  columns: readonly string[];
  idField: string;
  withActions: boolean;
  renderActions: (row: Row) => ReactNode;
}) {
  const { t } = useTranslation();
  return (
    <table>
      <caption>
        <Text>{caption}</Text>
      </caption>
      <thead>
        <tr>
          {columns.map((name) => (
            <th key={name} scope="col">
              <Text>{name}</Text>
            </th>
          ))}
          {withActions ? <th scope="col">{t('kit.actions')}</th> : null}
        </tr>
      </thead>
      <tbody>
        {rows.length === 0 ? (
          <tr>
            <td colSpan={Math.max(1, columns.length + (withActions ? 1 : 0))}>{t('table.empty')}</td>
          </tr>
        ) : (
          rows.map((row, at) => (
            <tr key={scalar(row[idField]) || String(at)}>
              {columns.map((name) => (
                <td key={name}>
                  <Text>{scalar(row[name])}</Text>
                </td>
              ))}
              {withActions ? <td>{renderActions(row)}</td> : null}
            </tr>
          ))
        )}
      </tbody>
    </table>
  );
}

/** The series of a reply value: rows, or the `items` of an object that holds them. */
function seriesOf(value: unknown): Row[] | undefined {
  if (Array.isArray(value)) return value.every(isRow) ? (value as Row[]) : undefined;
  if (isRow(value) && Array.isArray(value['items'])) return value['items'].filter(isRow);
  return undefined;
}

/** A report reply: every series as a table of its own, every other field as text. */
function ReplyTables({ data, caption }: { data: unknown; caption: string }) {
  const noActions = () => null;
  const whole = seriesOf(data);
  if (whole !== undefined) {
    return (
      <RowsTable
        caption={caption}
        rows={whole}
        columns={columnsOf(whole, undefined)}
        idField="id"
        withActions={false}
        renderActions={noActions}
      />
    );
  }
  if (!isRow(data)) return <ReplyDocument data={data} />;
  const series = Object.entries(data).flatMap(([name, value]) => {
    const rows = seriesOf(value);
    return rows === undefined ? [] : [[name, rows] as const];
  });
  const scalars = Object.fromEntries(Object.entries(data).filter(([, value]) => seriesOf(value) === undefined));
  return (
    <>
      {Object.keys(scalars).length === 0 ? null : <ReplyDocument data={scalars} />}
      {series.map(([name, rows]) => (
        <RowsTable
          key={name}
          caption={name}
          rows={rows}
          columns={columnsOf(rows, undefined)}
          idField="id"
          withActions={false}
          renderActions={noActions}
        />
      ))}
    </>
  );
}

const BODY_CHARS = 20_000;

/** A row's own document, and its body for a caller who may read bodies: always text, cut at a
 * fixed length. */
function RowDetailView({
  detail,
  row,
  context,
  onClose,
}: {
  detail: RowDetail;
  row: Row;
  context: Readonly<Record<string, string>>;
  onClose: () => void;
}) {
  const { t } = useTranslation();
  const { can } = useMe();
  const path = fillPath(detail.path, { ...context, ...row });
  const { state } = useLoad(async (signal) => (await request<unknown>('GET', path, { signal })).data, path);
  const [shown, setShown] = useState<string | undefined>(undefined);
  const [failure, setFailure] = useState<unknown>(undefined);
  const bodyRoute = detail.body !== undefined && can(detail.body.needs) ? detail.body.path : undefined;

  async function readBody(route: string) {
    setFailure(undefined);
    try {
      const reply = await request<unknown>('GET', fillPath(route, { ...context, ...row }));
      setShown(JSON.stringify(reply.data, null, 2).slice(0, BODY_CHARS));
    } catch (error) {
      setFailure(error);
    }
  }

  let content: ReactNode;
  if (state.status === 'loading') content = <p role="status">{t('shell.loading')}</p>;
  else if (state.status === 'error') content = <Failure error={state.error} />;
  else content = <ReplyDocument data={state.data} />;
  return (
    <div role="group" aria-label={t('kit.detail')}>
      {content}
      {bodyRoute === undefined ? null : (
        <button type="button" onClick={() => void readBody(bodyRoute)}>
          {t('actions.view_body')}
        </button>
      )}
      {failure === undefined ? null : <Failure error={failure} />}
      {shown === undefined ? null : (
        <pre>
          <Text>{shown}</Text>
        </pre>
      )}
      <button type="button" onClick={onClose}>
        {t('actions.close')}
      </button>
    </div>
  );
}

function ListView({ panel }: { panel: ListPanel }) {
  return (
    <>
      <LicenseNotice feature={panel.create?.widens} />
      <ParamGate path={panel.path}>{(context) => <ListData panel={panel} context={context} />}</ParamGate>
    </>
  );
}

/** The cursor a reply names for its next page. */
function nextCursor(data: unknown): string | undefined {
  const held = isRow(data) ? data['next_cursor'] : undefined;
  return typeof held === 'string' && held !== '' ? held : undefined;
}

function ListData({ panel, context }: { panel: ListPanel; context: Readonly<Record<string, string>> }) {
  const { t } = useTranslation();
  const offered = useOffered();
  const base = fillPath(panel.path, context);
  const [applied, setApplied] = useState<Values>({});
  const [span, setSpan] = useState<Values>(() =>
    panel.window === undefined ? {} : defaultWindow(panel.window),
  );
  const path = withQuery(base, { ...span, ...applied });
  const { state, reload } = useLoad(
    async (signal) => (await request<unknown>('GET', path, { signal })).data,
    path,
    panel.poll === undefined ? undefined : panel.poll * 1000,
  );
  const [secret, setSecret] = useState<string | undefined>(undefined);
  const [selected, setSelected] = useState<Row | undefined>(undefined);
  // The pages after the first, read by following the cursor; a fresh read drops them.
  const [extra, setExtra] = useState<{ rows: Row[]; next: string | undefined } | undefined>(undefined);
  const [moreFailure, setMoreFailure] = useState<unknown>(undefined);
  useEffect(() => {
    setExtra(undefined);
    setMoreFailure(undefined);
    setSelected(undefined);
  }, [state]);
  const idField = panel.idField ?? 'id';

  async function loadMore(cursor: string) {
    setMoreFailure(undefined);
    try {
      const reply = (await request<unknown>('GET', withQuery(path, { cursor }))).data;
      setExtra({ rows: [...(extra?.rows ?? []), ...(rowsOf(reply, panel.items) ?? [])], next: nextCursor(reply) });
    } catch (error) {
      setMoreFailure(error);
    }
  }

  let body: ReactNode;
  if (state.status === 'loading') {
    body = <p role="status">{t('shell.loading')}</p>;
  } else if (state.status === 'error') {
    body = <Failure error={state.error} />;
  } else {
    const first = rowsOf(state.data, panel.items);
    if (first === undefined) {
      body = <ReplyDocument data={state.data} />;
    } else {
      const rows = [...first, ...(extra?.rows ?? [])];
      const next = extra === undefined ? nextCursor(state.data) : extra.next;
      const columns = columnsOf(rows, panel.columns);
      const actions = (panel.rowActions ?? []).filter(offered);
      const flagged = panel.flag !== undefined && rows.some((row) => Boolean(row[panel.flag?.field ?? '']));
      body = (
        <>
          {panel.flag !== undefined && flagged ? <p data-notice={panel.flag.field}>{t(panel.flag.text)}</p> : null}
          <RowsTable
            caption={path}
            rows={rows}
            columns={columns}
            idField={idField}
            withActions={actions.length > 0 || panel.detail !== undefined}
            renderActions={(row) => (
              <>
                {panel.detail === undefined ? null : (
                  <button
                    type="button"
                    aria-label={`${t('actions.details')} ${scalar(row[idField])}`}
                    onClick={() => setSelected(row)}
                  >
                    {t('actions.details')}
                  </button>
                )}
                {actions.map((action) => (
                  <RowButton
                    key={action.key}
                    action={action}
                    row={row}
                    idField={idField}
                    context={context}
                    onDone={reload}
                    onSecret={setSecret}
                  />
                ))}
              </>
            )}
          />
          {next === undefined ? null : (
            <button type="button" onClick={() => void loadMore(next)}>
              {t('actions.load_more')}
            </button>
          )}
          {moreFailure === undefined ? null : <Failure error={moreFailure} />}
          {panel.detail === undefined || selected === undefined ? null : (
            <RowDetailView
              key={scalar(selected[idField])}
              detail={panel.detail}
              row={selected}
              context={context}
              onClose={() => setSelected(undefined)}
            />
          )}
        </>
      );
    }
  }

  return (
    <>
      {panel.window === undefined || panel.window.fixed === true ? null : (
        <WindowBar spec={panel.window} applied={span} onApply={setSpan} />
      )}
      <FilterBar names={panel.filters ?? []} onApply={setApplied} />
      {panel.create === undefined || !offered(panel.create) ? null : (
        <WriteForm actionKey="create" submit={panel.create} onDone={reload} context={context} />
      )}
      {secret === undefined ? null : <SecretOnce secret={secret} onDismiss={() => setSecret(undefined)} />}
      {body}
    </>
  );
}

function ReportView({ panel }: { panel: ReportPanel }) {
  return <ParamGate path={panel.path}>{(context) => <ReportData panel={panel} context={context} />}</ParamGate>;
}

function ReportData({ panel, context }: { panel: ReportPanel; context: Readonly<Record<string, string>> }) {
  const { t } = useTranslation();
  const base = fillPath(panel.path, context);
  const [applied, setApplied] = useState<Values>({});
  const [span, setSpan] = useState<Values>(() =>
    panel.window === undefined ? {} : defaultWindow(panel.window),
  );
  const path = withQuery(base, { ...span, ...applied });
  const { state } = useLoad(async (signal) => (await request<unknown>('GET', path, { signal })).data, path);
  let body: ReactNode;
  if (state.status === 'loading') body = <p role="status">{t('shell.loading')}</p>;
  else if (state.status === 'error') body = <Failure error={state.error} />;
  else body = <ReplyTables data={state.data} caption={path} />;
  return (
    <>
      {panel.window === undefined || panel.window.fixed === true ? null : (
        <WindowBar spec={panel.window} applied={span} onApply={setSpan} />
      )}
      <FilterBar names={panel.filters ?? []} onApply={setApplied} />
      {body}
    </>
  );
}

function SettingView({ panel }: { panel: SettingPanel }) {
  return (
    <>
      <LicenseNotice feature={panel.widens} />
      <ParamGate path={panel.path}>{(context) => <SettingData panel={panel} path={fillPath(panel.path, context)} />}</ParamGate>
    </>
  );
}

function SettingData({ panel, path }: { panel: SettingPanel; path: string }) {
  const { t } = useTranslation();
  const offered = useOffered();
  // A document never written reads as 404: the panel shows an empty document and the first write
  // carries no version.
  const { state, reload } = useLoad(
    (signal) =>
      request<unknown>('GET', path, { signal }).catch((error: unknown) => {
        if (error instanceof ApiError && error.status === 404) return undefined;
        throw error;
      }),
    path,
  );
  const [text, setText] = useState<string | undefined>(undefined);
  const [failure, setFailure] = useState<unknown>(undefined);
  const [invalid, setInvalid] = useState(false);
  // The write the gateway said would lock the caller out, with the IP and allowlist it named.
  const [lockout, setLockout] = useState<{ body: unknown; clientIp: string; allowlist: string[] } | undefined>(
    undefined,
  );
  const id = useId();

  if (state.status === 'loading') return <p role="status">{t('shell.loading')}</p>;
  if (state.status === 'error') return <Failure error={state.error} />;
  const { data, etag } = state.data ?? { data: undefined, etag: undefined };
  const whole =
    state.data === undefined ? {} : panel.value !== undefined && isRow(data) ? data[panel.value] : data;
  const held =
    panel.omit !== undefined && isRow(whole)
      ? Object.fromEntries(Object.entries(whole).filter(([name]) => !(panel.omit ?? []).includes(name)))
      : whole;
  const stored = panel.version !== undefined && isRow(data) ? data[panel.version] : undefined;
  const ifMatch =
    etag ?? (typeof stored === 'number' && stored > 0 ? `"${String(stored)}"` : undefined);
  const shown = text ?? JSON.stringify(held, null, 2);
  const writable = offered(panel);

  async function write(body: unknown, confirmed: boolean) {
    setFailure(undefined);
    setLockout(undefined);
    try {
      await request<unknown>(panel.method ?? 'PUT', path, {
        body,
        ...(ifMatch === undefined ? {} : { ifMatch }),
        ...(confirmed ? { headers: { 'x-confirm-lockout': 'true' } } : {}),
      });
      setText(undefined);
      reload();
    } catch (error) {
      const warned = lockoutOf(error);
      if (panel.confirmLockout === true && warned !== undefined) setLockout({ body, ...warned });
      else setFailure(error);
    }
  }

  async function save(event: FormEvent) {
    event.preventDefault();
    setInvalid(false);
    let parsed: unknown;
    try {
      parsed = JSON.parse(shown) as unknown;
    } catch {
      setInvalid(true);
      return;
    }
    await write(parsed, false);
  }

  if (!writable) {
    return <ReplyDocument data={held} />;
  }
  return (
    <form onSubmit={(event) => void save(event)} aria-label={t('actions.save')}>
      <label htmlFor={id}>{t('kit.document')}</label>
      <textarea id={id} value={shown} aria-invalid={invalid} onChange={(event) => setText(event.target.value)} />
      {invalid ? <p role="alert">{t('kit.invalidJson')}</p> : null}
      <button type="submit">{t('actions.save')}</button>
      {failure === undefined ? null : <Failure error={failure} />}
      {lockout === undefined ? null : (
        <div role="alert" data-lockout="true">
          <p>{t('kit.lockoutWarning', { ip: lockout.clientIp })}</p>
          <ul>
            {lockout.allowlist.map((entry) => (
              <li key={entry}>
                <Text>{entry}</Text>
              </li>
            ))}
          </ul>
          <button type="button" onClick={() => void write(lockout.body, true)}>
            {t('actions.confirm_lockout')}
          </button>
        </div>
      )}
    </form>
  );
}

/** The caller IP and allowlist of a `lockout_warning` refusal; undefined for any other failure. */
function lockoutOf(error: unknown): { clientIp: string; allowlist: string[] } | undefined {
  if (!(error instanceof ApiError) || error.status !== 409 || error.code !== 'lockout_warning') return undefined;
  const details = error.details as { client_ip?: unknown; allowlist?: unknown } | null;
  return {
    clientIp: typeof details?.client_ip === 'string' ? details.client_ip : '',
    allowlist: Array.isArray(details?.allowlist) ? details.allowlist.filter((e): e is string => typeof e === 'string') : [],
  };
}

/** Sends the chosen bitmap as the raw body. The gateway sniffs the bytes and refuses SVG and
 * oversize files; its answer is shown as it is. */
function UploadView({ panel }: { panel: UploadPanel }) {
  const { t } = useTranslation();
  const offered = useOffered();
  const id = useId();
  const [failure, setFailure] = useState<unknown>(undefined);
  const [stored, setStored] = useState(false);
  if (!offered(panel)) {
    return panel.widens === undefined || offered({ widens: panel.widens }) ? null : (
      <p data-gated={panel.widens}>{t('kit.licenseLocked', { feature: panel.widens })}</p>
    );
  }

  async function send(file: File) {
    setFailure(undefined);
    setStored(false);
    const headers = new Headers({ 'content-type': 'application/octet-stream' });
    const token = readCsrfToken();
    if (token !== undefined) headers.set('x-csrf-token', token);
    try {
      const resp = await runtime.fetch(`${runtime.base}${panel.path}`, {
        method: 'PUT',
        headers,
        credentials: 'same-origin',
        body: await file.arrayBuffer(),
      });
      if (!resp.ok) throw await toApiError(resp);
      setStored(true);
    } catch (error) {
      setFailure(error);
    }
  }

  return (
    <div>
      <label htmlFor={id}>{t(`uploads.${panel.path.split('/').pop() ?? 'file'}`)}</label>
      <input
        id={id}
        type="file"
        accept="image/png,image/jpeg,image/gif,image/webp,image/x-icon"
        onChange={(event) => {
          const file = event.target.files?.[0];
          if (file !== undefined) void send(file);
        }}
      />
      {stored ? <p role="status">{t('kit.uploaded')}</p> : null}
      {failure === undefined ? null : <Failure error={failure} />}
    </div>
  );
}

export function PanelView({ panel }: { panel: Panel }) {
  const { t } = useTranslation();
  const offered = useOffered();
  switch (panel.kind) {
    case 'list':
      return <ListView panel={panel} />;
    case 'setting':
      return <SettingView panel={panel} />;
    case 'form':
      if (offered(panel.submit)) {
        return <WriteForm actionKey={panel.action} submit={panel.submit} onDone={() => undefined} />;
      }
      return panel.submit.widens !== undefined && !offered({ widens: panel.submit.widens }) ? (
        <p data-gated={panel.submit.widens}>{t('kit.licenseLocked', { feature: panel.submit.widens })}</p>
      ) : null;
    case 'upload':
      return <UploadView panel={panel} />;
    case 'integration_form':
      return <IntegrationForm panel={panel} />;
    case 'note':
      return <p>{t(panel.text)}</p>;
    case 'report':
      return <ReportView panel={panel} />;
    case 'widget':
      return <WidgetView panel={panel} />;
    case 'unavailable':
      return (
        <div role="status" data-unavailable="true">
          <p>{t('kit.unavailable')}</p>
          <ul>
            {panel.routes.map((route) => (
              <li key={route}>
                <code>
                  <Text>{route}</Text>
                </code>
              </li>
            ))}
          </ul>
        </div>
      );
  }
}

