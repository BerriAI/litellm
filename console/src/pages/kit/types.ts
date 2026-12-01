/** What a page is made of. A page is the list of function keys `pages.json` declares for it; this
 * file says, for each key, which management routes the function calls and which controls it
 * shows. Nothing here names data: rows, columns' values and replies come from the gateway. */

export type FieldType = 'text' | 'number' | 'bool' | 'json' | 'list' | 'password';

export interface Field {
  name: string;
  type?: FieldType;
  required?: boolean;
}

export type Method = 'POST' | 'PUT' | 'PATCH' | 'DELETE';

/** One write. `{name}` segments of `path` are filled from the form's field of that name (or the
 * row's field, in a row action) and left out of the body. */
export interface Submit {
  method: Method;
  path: string;
  fields?: readonly Field[];
  /** A fixed body, merged under the form's fields. */
  body?: Readonly<Record<string, unknown>>;
  /** The reply field that holds a secret to show once, and never keep. */
  secret?: string;
  /** A path to read first: its `ETag` becomes the `If-Match` of the write. */
  etagFrom?: string;
  /** A prefix the gateway-visible value of `field` always starts with (an integration's key name). */
  prefix?: { field: string; value: string };
  /** The permission that shows the control; absent means anyone who may see the page. */
  needs?: string;
  /** The licensed feature the write widens: without it the control is not offered. */
  widens?: string;
}

export interface RowAction extends Omit<Submit, 'fields'> {
  key: string;
  confirm?: boolean;
}

export interface ListPanel {
  kind: 'list';
  path: string;
  /** The reply field that holds the rows when the reply is an object. */
  items?: string;
  /** The row field that names a row. */
  idField?: string;
  columns?: readonly string[];
  /** Query parameters the reader may set (`q`, `state`): sent only when filled in. */
  filters?: readonly string[];
  /** `{name}` segments of `path` are asked for before the list is read; row actions and the
   * create form see them too. */
  rowActions?: readonly RowAction[];
  create?: Submit;
}

export interface FormPanel {
  kind: 'form';
  /** The `actions.<key>` label of its button. */
  action: string;
  submit: Submit;
}

/** A settings document read with GET and written whole with PUT under the `ETag` read. */
export interface SettingPanel {
  kind: 'setting';
  path: string;
  /** The write method; the document is sent whole as the body. */
  method?: 'PUT' | 'PATCH';
  /** The reply field that holds the document. */
  value?: string;
  /** The reply field that holds the version, sent as `If-Match` when the reply has no ETag. */
  version?: string;
  needs?: string;
  widens?: string;
}

/** The route the function needs is not in the gateway yet: the page says so and lists it. */
export interface UnavailablePanel {
  kind: 'unavailable';
  routes: readonly string[];
}

/** A fixed explanation, an `i18n` key. */
export interface NotePanel {
  kind: 'note';
  text: string;
}

/** A bitmap sent as the raw body of a PUT (the branding logo and favicon). */
export interface UploadPanel {
  kind: 'upload';
  path: string;
  needs?: string;
  widens?: string;
}

/** The destination form of integrations: generated from the schema each kind publishes. */
export interface IntegrationFormPanel {
  kind: 'integration_form';
  needs?: string;
}

export type Panel =
  | ListPanel
  | FormPanel
  | SettingPanel
  | UnavailablePanel
  | NotePanel
  | UploadPanel
  | IntegrationFormPanel;

export type PageSpec = Readonly<Record<string, Panel | readonly Panel[]>>;

export function panelsOf(entry: Panel | readonly Panel[] | undefined): readonly Panel[] {
  if (entry === undefined) return [];
  return 'kind' in entry ? [entry] : entry;
}
