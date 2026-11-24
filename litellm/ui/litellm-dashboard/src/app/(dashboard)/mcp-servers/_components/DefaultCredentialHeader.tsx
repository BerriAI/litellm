import { useTranslation } from "react-i18next";
import { codeSamples } from "@/i18n/untranslated/codeSamples";

/** Row 1 of the credentials list. The server form's own auth fields follow it as that row's body. */
const DefaultCredentialHeader = () => {
  const { t } = useTranslation();
  return (
    <div className="flex flex-wrap items-baseline gap-x-3 rounded-lg border border-border bg-card px-4 py-3">
      <span className="font-mono text-sm font-semibold">{codeSamples.mcpServers.defaultProfileId}</span>
      <span className="text-xs text-muted-foreground">{t("mcpServers.additionalAuth.defaultHint")}</span>
    </div>
  );
};

export default DefaultCredentialHeader;
