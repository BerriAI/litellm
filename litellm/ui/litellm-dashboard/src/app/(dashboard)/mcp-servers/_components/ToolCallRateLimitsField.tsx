import { useTranslation } from "react-i18next";

import { Textarea } from "@/components/ui/textarea";
import { codeSamples } from "@/i18n/untranslated/codeSamples";

import { McpFormField } from "./McpFormField";
import { parseToolCallRateLimits } from "./toolCallRateLimits";

export const ToolCallRateLimitsField = () => {
  const { t } = useTranslation();
  return (
    <McpFormField
      name="tool_call_rate_limits_json"
      label={t("mcpServers.toolCallRateLimits.label")}
      rules={{
        validate: (value) => parseToolCallRateLimits(value).kind === "ok" || t("mcpServers.toolCallRateLimits.invalid"),
      }}
    >
      {(control) => (
        <>
          <Textarea
            {...control}
            aria-describedby={[control["aria-describedby"], "tool_call_rate_limits_hint"].filter(Boolean).join(" ")}
            value={typeof control.value === "string" ? control.value : ""}
            placeholder={codeSamples.mcpServers.toolCallRateLimitsJson}
            className="font-mono"
          />
          <p id="tool_call_rate_limits_hint" className="text-sm text-muted-foreground">
            {t("mcpServers.toolCallRateLimits.description")}
          </p>
        </>
      )}
    </McpFormField>
  );
};
