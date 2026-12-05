/** What a page is made of. A page is the list of function keys `pages.json` declares for it; this
 * file says, for each key, which management routes the function calls and which controls it
 * shows. Nothing here names data: rows, columns' values and replies come from the gateway. */

/** `secret_json` is a JSON document typed into a masked input and sent once: a credential payload. */
export type FieldType = 'text' | 'number' | 'bool' | 'json' | 'list' | 'password' | 'secret_json';

export interface Field {
  name: string;
  /** The `fields.<label>` text of the control, when the body name is not the right word for it. */
  label?: string;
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
  /** The row field or form field that holds the version the writer read (a list column): it becomes
   * the `If-Match` of the write and is not part of the body. */
  ifMatchFrom?: string;
  /** Row fields copied into the body of a row action (a catalog version's `doc_kind`). */
  rowFields?: readonly string[];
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

/** The span of days or instants a read covers. The form offers `from` and `to`, prefilled with the
 * last `days`, and refuses a span the gateway would refuse (`maxDays`) before sending anything. */
export interface WindowSpec {
  days: number;
  maxDays: number;
  /** `from` and `to` are RFC 3339 instants (request logs, audit logs), not `YYYY-MM-DD` days. */
  timestamps?: boolean;
  /** `to` is a day that is part of the window (analytics); otherwise the window is `[from, to)`. */
  inclusive?: boolean;
  /** No form: the window is the default one (a home page card). */
  fixed?: boolean;
}

/** A row's own read: its document, and the body of a request log under its own permission. */
export interface RowDetail {
  path: string;
  body?: { path: string; needs: string };
}

export interface ListPanel {
  kind: 'list';
  path: string;
  /** Read again every this many seconds, without showing the loading state. */
  poll?: number;
  window?: WindowSpec;
  detail?: RowDetail;
  /** A notice (an `i18n` key) shown when any row has a truthy `field`: sampled rows. */
  flag?: { field: string; text: string };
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
  /** Fields of a reply that is the document itself which are not part of the document written back. */
  omit?: readonly string[];
  /** A write the gateway refuses with `lockout_warning` (it would lock the caller out) is shown
   * with the caller IP and the allowlist, and sent again with `X-Confirm-Lockout: true` only when
   * the reader confirms. */
  confirmLockout?: boolean;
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

/** A read-only report: a reply that holds one or several series, each shown as a table. */
export interface ReportPanel {
  kind: 'report';
  path: string;
  window?: WindowSpec;
  /** Query parameters the reader may set (`group_by`, `granularity`), sent only when filled in. */
  filters?: readonly string[];
}

export type WidgetName =
  | 'spend_export'
  | 'api_reference'
  | 'transform_request'
  | 'release_notes'
  | 'trace_link'
  | 'provider_connections'
  | 'client_config'
  | 'ui_plugins'
  | 'evaluation_settings'
  | 'mcp_draft_oauth';

/** A control that is more than a request: one component of the console, named. */
export interface WidgetPanel {
  kind: 'widget';
  name: WidgetName;
  needs?: string;
}

export type Panel =
  | ListPanel
  | FormPanel
  | SettingPanel
  | UnavailablePanel
  | NotePanel
  | UploadPanel
  | IntegrationFormPanel
  | ReportPanel
  | WidgetPanel;

export type PageSpec = Readonly<Record<string, Panel | readonly Panel[]>>;

export function panelsOf(entry: Panel | readonly Panel[] | undefined): readonly Panel[] {
  if (entry === undefined) return [];
  return 'kind' in entry ? [entry] : entry;
}
