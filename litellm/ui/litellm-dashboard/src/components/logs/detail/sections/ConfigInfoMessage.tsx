import React from "react";
import { ChevronRight } from "lucide-react";
import { Trans, useTranslation } from "react-i18next";

interface ConfigInfoMessageProps {
  show: boolean;
}

export const ConfigInfoMessage: React.FC<ConfigInfoMessageProps> = ({ show }) => {
  const { t } = useTranslation();
  if (!show) return null;

  return (
    <details className="group rounded-lg border border-border bg-card p-4">
      <summary className="flex cursor-pointer items-center gap-2 rounded-sm text-sm font-medium text-foreground hover:text-muted-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring">
        <ChevronRight
          aria-hidden="true"
          className="size-4 shrink-0 text-muted-foreground transition-transform group-open:rotate-90 motion-reduce:transition-none"
        />
        {t("logs.detail.configInfo.title")}
      </summary>
      <div className="mt-3 flex items-start">
        <div className="text-info mr-3 shrink-0 mt-0.5">
          <svg
            aria-hidden="true"
            xmlns="http://www.w3.org/2000/svg"
            width="20"
            height="20"
            viewBox="0 0 24 24"
            fill="none"
            stroke="currentColor"
            strokeWidth="2"
            strokeLinecap="round"
            strokeLinejoin="round"
          >
            <circle cx="12" cy="12" r="10"></circle>
            <line x1="12" y1="16" x2="12" y2="12"></line>
            <line x1="12" y1="8" x2="12.01" y2="8"></line>
          </svg>
        </div>
        <div>
          <p className="text-sm text-info mt-1">
            <Trans
              i18nKey="logs.detail.configInfo.description"
              components={{ code: <code className="bg-info/15 px-1 py-0.5 rounded-sm" />, strong: <strong /> }}
            />
          </p>
          <pre className="mt-2 overflow-auto bg-muted/50 p-3 text-xs font-mono">
            {`general_settings:
  store_model_in_db: true
  store_prompts_in_spend_logs: true`}
          </pre>
          <p className="text-xs text-info mt-2">{t("logs.detail.configInfo.note")}</p>
        </div>
      </div>
    </details>
  );
};
