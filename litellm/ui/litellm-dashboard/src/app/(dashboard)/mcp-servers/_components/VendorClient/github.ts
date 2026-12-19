import { v4 as uuidv4 } from "uuid";
import { createApiClient } from "@/lib/http/client";
import { getSecureItem, setSecureItem } from "@/utils/secureStorage";

const githubApi = createApiClient({ getBaseUrl: () => "https://api.github.com" });

const STATE_KEY = "litellm-github-app-state";

export interface CreatedGitHubApp {
  client_id: string;
  client_secret: string;
  installUrl: string;
}

export const githubAppManifest = (gatewayCallback: string, returnUrl: string, suffix: string) => ({
  name: `LiteLLM MCP ${suffix}`,
  url: new URL(gatewayCallback).origin,
  redirect_url: returnUrl,
  callback_urls: [gatewayCallback],
  public: false,
  default_permissions: { contents: "write", issues: "write", pull_requests: "write", metadata: "read" },
});

export const githubAppFormAction = (organization: string, state: string): string => {
  const owner = organization.trim() ? `organizations/${encodeURIComponent(organization.trim())}/` : "";
  return `https://github.com/${owner}settings/apps/new?state=${encodeURIComponent(state)}`;
};

/** GitHub only takes a manifest as a form post from the admin's own signed-in browser. */
export const openGitHubAppForm = (gatewayCallback: string, organization: string): void => {
  const state = uuidv4();
  setSecureItem(STATE_KEY, state);
  const returnUrl = `${window.location.origin}${window.location.pathname}`;
  const form = document.createElement("form");
  form.method = "post";
  form.action = githubAppFormAction(organization, state);
  const manifest = document.createElement("input");
  manifest.type = "hidden";
  manifest.name = "manifest";
  manifest.value = JSON.stringify(githubAppManifest(gatewayCallback, returnUrl, state.slice(0, 4)));
  form.appendChild(manifest);
  document.body.appendChild(form);
  form.submit();
};

export const takeGitHubState = (): string | null => {
  const state = getSecureItem(STATE_KEY);
  window.sessionStorage.removeItem(STATE_KEY);
  return state;
};

export const exchangeGitHubCode = async (code: string): Promise<CreatedGitHubApp> => {
  const path = `/app-manifests/${encodeURIComponent(code)}/conversions`;
  const app = await githubApi.post(path, { credentials: "omit" });
  return {
    client_id: app.client_id,
    client_secret: app.client_secret,
    installUrl: `${app.html_url}/installations/new`,
  };
};
