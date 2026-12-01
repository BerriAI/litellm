import { request } from '../../api/request';

/** What `GET /ui/v1/config` publishes without a session: the branding, which sign-in methods
 * exist, whether the gateway has an administrator yet, and the console feature flags. */
export interface FullUiConfig {
  features: Record<string, boolean>;
  login: { local?: boolean; providers?: { id: string; name: string; kind: string }[] };
  bootstrap: { initialized?: boolean };
  public_catalog: boolean;
  data_plane_base_url: string;
  default_language: string;
}

export const getFullUiConfig = () => request<FullUiConfig>('GET', '/ui/v1/config');
