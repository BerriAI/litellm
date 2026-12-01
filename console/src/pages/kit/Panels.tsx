import { useId, useState } from 'react';
import type { FormEvent, ReactNode } from 'react';
import { useTranslation } from 'react-i18next';

import { request, runtime } from '../../api/request';
import { readCsrfToken } from '../../auth/csrf';
import { useMe } from '../../auth/AuthProvider';
import { ConfirmDialog } from '../../components/ConfirmDialog';
import { Text } from '../../components/Text';
import { toApiError } from '../../api/errors';
import { Failure } from './Failure';
import { IntegrationForm } from './IntegrationForm';
import { SecretOnce } from './SecretOnce';
import { useLoad } from './useLoad';
import type { Field, ListPanel, Panel, RowAction, SettingPanel, Submit, UploadPanel } from './types';
import { FieldError, fillPath, pathParams, perform } from './write';
import type { Values } from './write';

type Row = Record<string, unknown>;

/** Whether the caller is offered a write: it holds the permission it needs, and the licensed
 * feature it would widen is licensed. Narrowing writes (delete, disable) carry no `widens`. */
function useOffered() {
  const { can, licensed } = useMe();
  return (submit: { needs?: string | undefined; widens?: string | undefined }) =>
    (submit.needs === undefined || can(submit.needs)) &&
    (submit.widens === undefined || licensed(submit.widens));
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
  const label = t(`fields.${field.name}`);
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

function ListView({ panel }: { panel: ListPanel }) {
  return <ParamGate path={panel.path}>{(context) => <ListData panel={panel} context={context} />}</ParamGate>;
}

function ListData({ panel, context }: { panel: ListPanel; context: Readonly<Record<string, string>> }) {
  const { t } = useTranslation();
  const offered = useOffered();
  const base = fillPath(panel.path, context);
  const [draft, setDraft] = useState<Values>({});
  const [applied, setApplied] = useState<Values>({});
  const path = withQuery(base, applied);
  const { state, reload } = useLoad(
    async (signal) => (await request<unknown>('GET', path, { signal })).data,
    path,
  );
  const [secret, setSecret] = useState<string | undefined>(undefined);
  const idField = panel.idField ?? 'id';

  let body: ReactNode;
  if (state.status === 'loading') {
    body = <p role="status">{t('shell.loading')}</p>;
  } else if (state.status === 'error') {
    body = <Failure error={state.error} />;
  } else {
    const rows = rowsOf(state.data, panel.items);
    if (rows === undefined) {
      body = <ReplyDocument data={state.data} />;
    } else {
      const columns = columnsOf(rows, panel.columns);
      const actions = (panel.rowActions ?? []).filter(offered);
      body = (
        <table>
          <caption>
            <Text>{path}</Text>
          </caption>
          <thead>
            <tr>
              {columns.map((name) => (
                <th key={name} scope="col">
                  <Text>{name}</Text>
                </th>
              ))}
              {actions.length === 0 ? null : (
                <th scope="col">{t('kit.actions')}</th>
              )}
            </tr>
          </thead>
          <tbody>
            {rows.length === 0 ? (
              <tr>
                <td colSpan={Math.max(1, columns.length + (actions.length === 0 ? 0 : 1))}>
                  {t('table.empty')}
                </td>
              </tr>
            ) : (
              rows.map((row, at) => (
                <tr key={scalar(row[idField]) || String(at)}>
                  {columns.map((name) => (
                    <td key={name}>
                      <Text>{scalar(row[name])}</Text>
                    </td>
                  ))}
                  {actions.length === 0 ? null : (
                    <td>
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
                    </td>
                  )}
                </tr>
              ))
            )}
          </tbody>
        </table>
      );
    }
  }

  return (
    <>
      {(panel.filters ?? []).length === 0 ? null : (
        <form
          role="search"
          aria-label={t('kit.filter')}
          onSubmit={(event) => {
            event.preventDefault();
            setApplied(draft);
          }}
        >
          {(panel.filters ?? []).map((name) => (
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
      )}
      {panel.create === undefined || !offered(panel.create) ? null : (
        <WriteForm actionKey="create" submit={panel.create} onDone={reload} context={context} />
      )}
      {panel.create?.widens !== undefined && !offered({ widens: panel.create.widens }) ? (
        <p data-gated={panel.create.widens}>{t('kit.licenseLocked', { feature: panel.create.widens })}</p>
      ) : null}
      {secret === undefined ? null : <SecretOnce secret={secret} onDismiss={() => setSecret(undefined)} />}
      {body}
    </>
  );
}

function SettingView({ panel }: { panel: SettingPanel }) {
  return <ParamGate path={panel.path}>{(context) => <SettingData panel={panel} path={fillPath(panel.path, context)} />}</ParamGate>;
}

function SettingData({ panel, path }: { panel: SettingPanel; path: string }) {
  const { t } = useTranslation();
  const offered = useOffered();
  const { state, reload } = useLoad((signal) => request<unknown>('GET', path, { signal }), path);
  const [text, setText] = useState<string | undefined>(undefined);
  const [failure, setFailure] = useState<unknown>(undefined);
  const [invalid, setInvalid] = useState(false);
  const id = useId();

  if (state.status === 'loading') return <p role="status">{t('shell.loading')}</p>;
  if (state.status === 'error') return <Failure error={state.error} />;
  const { data, etag } = state.data;
  const held = panel.value !== undefined && isRow(data) ? data[panel.value] : data;
  const stored = panel.version !== undefined && isRow(data) ? data[panel.version] : undefined;
  const ifMatch =
    etag ?? (typeof stored === 'number' && stored > 0 ? `"${String(stored)}"` : undefined);
  const shown = text ?? JSON.stringify(held, null, 2);
  const writable = offered(panel);

  async function save(event: FormEvent) {
    event.preventDefault();
    setFailure(undefined);
    setInvalid(false);
    let parsed: unknown;
    try {
      parsed = JSON.parse(shown) as unknown;
    } catch {
      setInvalid(true);
      return;
    }
    try {
      await request<unknown>(panel.method ?? 'PUT', path, {
        body: parsed,
        ...(ifMatch === undefined ? {} : { ifMatch }),
      });
      setText(undefined);
      reload();
    } catch (error) {
      setFailure(error);
    }
  }

  if (!writable) {
    return (
      <>
        <ReplyDocument data={held} />
        {panel.widens === undefined || offered({ widens: panel.widens }) ? null : (
          <p data-gated={panel.widens}>{t('kit.licenseLocked', { feature: panel.widens })}</p>
        )}
      </>
    );
  }
  return (
    <form onSubmit={(event) => void save(event)} aria-label={t('actions.save')}>
      <label htmlFor={id}>{t('kit.document')}</label>
      <textarea id={id} value={shown} aria-invalid={invalid} onChange={(event) => setText(event.target.value)} />
      {invalid ? <p role="alert">{t('kit.invalidJson')}</p> : null}
      <button type="submit">{t('actions.save')}</button>
      {failure === undefined ? null : <Failure error={failure} />}
    </form>
  );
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

