import { dataPlaneRequest, request } from './request';

/** Wire types of the endpoints the shell and the assistant call. The generated `schema.d.ts`
 * replaces them once `xtask openapi` publishes `openapi/admin.json`. */
export interface Grant {
  role: string;
  scope: { type: 'platform' } | { type: 'org' | 'team' | 'project'; id: string };
}

/** `nav_visibility` and `page_access` of `ui-settings` as they bind one caller. */
export interface Navigation {
  nav_visibility: string[];
  page_access: string[];
}

export interface Me {
  caller: 'session' | 'key' | 'master_key' | 'external';
  user_id: string | null;
  grants: Grant[];
  /** Permission names (`<resource>:<action>`) the caller holds; absent means none are known. */
  permissions?: string[];
  /** Licensed feature ids; absent means none are known. */
  features?: Record<string, boolean>;
  /** The page lists that bind this caller (`ui-settings`, user rulings 82 and 83): the pages the
   * navigation lists and the pages the console opens; an empty list sets no limit. `null` (could not
   * be read) or absent: no page opens. */
  navigation?: Navigation | null;
}

export interface UiConfig {
  data_plane_base_url: string;
  default_language?: string;
}

export interface PlaygroundKey {
  key_id: string;
  secret: string;
  expires_at: string;
}

export const getMe = () => request<Me>('GET', '/admin/v1/me');

export const getUiConfig = () => request<UiConfig>('GET', '/ui/v1/config');

export const login = (email: string, password: string) =>
  request<unknown>('POST', '/auth/v1/local/login', { body: { email, password } });

export const logout = () => request<unknown>('POST', '/auth/v1/logout');

export const issuePlaygroundKey = (teamId: string) =>
  request<PlaygroundKey>('POST', '/admin/v1/me/playground-keys', { body: { team_id: teamId } });

export interface ModelEntry {
  id: string;
}

export const listModels = (dataPlaneBase: string, bearer: string, signal?: AbortSignal) =>
  dataPlaneRequest<{ data: ModelEntry[] }>(
    'GET',
    `${dataPlaneBase}/v1/models`,
    bearer,
    signal === undefined ? {} : { signal },
  );
