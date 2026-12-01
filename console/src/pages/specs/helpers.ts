import type {
  Field,
  FormPanel,
  IntegrationFormPanel,
  ListPanel,
  NotePanel,
  ReportPanel,
  RowAction,
  SettingPanel,
  Submit,
  UnavailablePanel,
  UploadPanel,
  WidgetName,
  WidgetPanel,
} from '../kit/types';

/** The function needs a management route the gateway does not have yet. */
export const unavailable = (...routes: string[]): UnavailablePanel => ({ kind: 'unavailable', routes });

export const integrationForm = (needs?: string): IntegrationFormPanel => ({
  kind: 'integration_form',
  ...(needs === undefined ? {} : { needs }),
});

export const note = (text: string): NotePanel => ({ kind: 'note', text });

export const upload = (path: string, rest: Omit<UploadPanel, 'kind' | 'path'> = {}): UploadPanel => ({
  kind: 'upload',
  path,
  ...rest,
});

export const list = (path: string, rest: Omit<ListPanel, 'kind' | 'path'> = {}): ListPanel => ({
  kind: 'list',
  path,
  ...rest,
});

export const form = (action: string, submit: Submit): FormPanel => ({ kind: 'form', action, submit });

export const setting = (path: string, rest: Omit<SettingPanel, 'kind' | 'path'> = {}): SettingPanel => ({
  kind: 'setting',
  path,
  ...rest,
});

export const row = (key: string, method: RowAction['method'], path: string, rest: Omit<RowAction, 'key' | 'method' | 'path'> = {}): RowAction => ({
  key,
  method,
  path,
  ...rest,
});

/** The whole JSON object of a request whose shape the gateway owns. */
export const body: Field = { name: 'body', type: 'json', required: true };
export const id: Field = { name: 'id', required: true };
export const text = (name: string, required = false): Field => ({ name, required });
export const names = (name: string): Field => ({ name, type: 'list' });

/** A narrowing row action every list of a deletable resource shows. */
export const remove = (path: string, needs?: string): RowAction =>
  row('delete', 'DELETE', path, { confirm: true, ...(needs === undefined ? {} : { needs }) });

export const report = (path: string, rest: Omit<ReportPanel, 'kind' | 'path'> = {}): ReportPanel => ({
  kind: 'report',
  path,
  ...rest,
});

export const widget = (name: WidgetName, needs?: string): WidgetPanel => ({
  kind: 'widget',
  name,
  ...(needs === undefined ? {} : { needs }),
});

export const num = (name: string, required = false): Field => ({ name, type: 'number', required });
export const json = (name: string, required = false): Field => ({ name, type: 'json', required });
export const secretJson = (name: string, required = false): Field => ({ name, type: 'secret_json', required });
