import { parseAsString, useQueryStates } from "nuqs";
import { useEffect, useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import { toast } from "@/lib/toast";
import { type CreatedGitHubApp, exchangeGitHubCode, takeGitHubState } from "./github";

/** GitHub sends the admin back with a code that works once, so the result lives only in memory. */
export const useGitHubAppReturn = (): CreatedGitHubApp | null => {
  const { t } = useTranslation();
  const [{ code, state }, setReturn] = useQueryStates({ code: parseAsString, state: parseAsString });
  const [app, setApp] = useState<CreatedGitHubApp | null>(null);
  const handled = useRef(false);

  useEffect(() => {
    if (!code || !state || handled.current) return;
    handled.current = true;
    void setReturn({ code: null, state: null }, { history: "replace" });
    if (takeGitHubState() !== state) {
      toast.error(t("mcpServers.vendorClient.github.stateMismatch"));
      return;
    }
    exchangeGitHubCode(code)
      .then(setApp)
      .catch(() => toast.error(t("mcpServers.vendorClient.github.exchangeFailed")));
  }, [code, state, setReturn, t]);

  return app;
};
