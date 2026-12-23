import { parseAsString, useQueryStates } from "nuqs";
import { useEffect, useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import { v4 as uuidv4 } from "uuid";
import { createApiClient } from "@/lib/http/client";
import { toast } from "@/lib/toast";
import { getSecureItem, setSecureItem } from "@/utils/secureStorage";

const STATE_KEY = "litellm-github-app-state";
const RETURN_PARAMS = { code: parseAsString, state: parseAsString };
const githubApi = createApiClient({ getBaseUrl: () => "https://api.github.com" });

interface CreatedGitHubApp {
  client_id: string;
  client_secret: string;
  installUrl: string;
}

/** Sends the admin to GitHub with the app already filled in. GitHub brings them back to this page. */
export const openGitHubAppForm = (gatewayCallback: string, organization: string): void => {
  const state = uuidv4();
  setSecureItem(STATE_KEY, state);
  const manifest = {
    name: `LiteLLM MCP ${state.slice(0, 4)}`,
    url: new URL(gatewayCallback).origin,
    redirect_url: `${window.location.origin}${window.location.pathname}`,
    callback_urls: [gatewayCallback],
    public: false,
    default_permissions: {
      contents: "write",
      issues: "write",
      pull_requests: "write",
      metadata: "read",
      checks: "read",
      statuses: "read",
      members: "read",
    },
  };
  const owner = organization.trim() ? `organizations/${encodeURIComponent(organization.trim())}/` : "";
  const form = document.createElement("form");
  form.method = "post";
  form.action = `https://github.com/${owner}settings/apps/new?state=${encodeURIComponent(state)}`;
  const field = document.createElement("input");
  field.type = "hidden";
  field.name = "manifest";
  field.value = JSON.stringify(manifest);
  form.appendChild(field);
  document.body.appendChild(form);
  form.requestSubmit();
};

const exchangeCode = async (code: string): Promise<CreatedGitHubApp> => {
  const path = `/app-manifests/${encodeURIComponent(code)}/conversions`;
  const app = await githubApi.post(path, { credentials: "omit" });
  return {
    client_id: app.client_id,
    client_secret: app.client_secret,
    installUrl: `${app.html_url}/installations/new`,
  };
};

/** The app GitHub sends the admin back with. This is the only copy of its secret, so save it at once. */
export const useReturnedGitHubApp = (canEdit: boolean) => {
  const { t } = useTranslation();
  const [{ code, state }, setReturn] = useQueryStates(RETURN_PARAMS);
  const [app, setApp] = useState<CreatedGitHubApp | null>(null);
  const isHandled = useRef(false);

  useEffect(() => {
    if (!canEdit || isHandled.current) return;
    if (!code || !state) return;
    // Only a tab that started an app has a state, so any other address is not ours to read or change
    const expected = getSecureItem(STATE_KEY);
    if (expected === null) return;
    isHandled.current = true;
    void setReturn({ code: null, state: null }, { history: "replace" });
    if (expected !== state) {
      toast.error(t("mcpServers.vendorClient.github.stateMismatch"));
      return;
    }
    window.sessionStorage.removeItem(STATE_KEY);
    exchangeCode(code).then(setApp, () => toast.error(t("mcpServers.vendorClient.github.exchangeFailed")));
  }, [canEdit, code, state, setReturn, t]);

  return { app, forgetApp: () => setApp(null) };
};
