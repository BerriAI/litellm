import { Plus, Wrench, X } from "lucide-react";
import { useTranslation } from "react-i18next";

import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";

import { McpFormField } from "./McpFormField";
import { getToolCallRateLimitsDraft, parseToolCallRateLimits } from "./toolCallRateLimits";

const callerScopes = [
  ["perUser", "user"],
  ["perTeam", "team"],
] as const;

const RpmInput = ({
  id,
  label,
  value,
  onChange,
  onBlur,
  invalid,
  describedBy,
  required = false,
}: {
  id: string;
  label: string;
  value: string;
  onChange: (value: string) => void;
  onBlur: () => void;
  invalid: "true" | undefined;
  describedBy: string;
  required?: boolean;
}) => {
  const { t } = useTranslation();
  return (
    <div className="relative w-44 shrink-0">
      <Input
        id={id}
        aria-label={label}
        aria-invalid={invalid}
        aria-describedby={describedBy}
        aria-required={required || undefined}
        type="number"
        min={0}
        max={2_147_483_647}
        step={1}
        value={value}
        onChange={(event) => onChange(event.target.value)}
        onBlur={onBlur}
        placeholder={t(`mcpServers.toolCallRateLimits.${required ? "required" : "unlimited"}`)}
        className="bg-background pr-20 tabular-nums"
      />
      <span
        aria-hidden="true"
        className="pointer-events-none absolute inset-y-0 right-3 flex items-center text-xs text-muted-foreground"
      >
        {t("mcpServers.toolCallRateLimits.unit")}
      </span>
    </div>
  );
};

export const ToolCallRateLimitsField = () => {
  const { t } = useTranslation();
  const hintId = "tool_call_rate_limits_hint";
  return (
    <McpFormField
      name="tool_call_rate_limits_json"
      rules={{
        validate: (value) => parseToolCallRateLimits(value).kind === "ok" || t("mcpServers.toolCallRateLimits.invalid"),
      }}
    >
      {(control) => {
        const draft = getToolCallRateLimitsDraft(control.value);
        const describedBy = [control["aria-describedby"], hintId].filter(Boolean).join(" ");
        return (
          <fieldset className="min-w-0 space-y-3">
            <legend className="text-sm font-medium">{t("mcpServers.toolCallRateLimits.label")}</legend>
            <p className="text-xs text-muted-foreground">{t("mcpServers.toolCallRateLimits.description")}</p>
            <div className="divide-y rounded-lg border">
              {callerScopes.map(([key, scope]) => (
                <div key={key} className="flex flex-wrap items-center justify-between gap-3 px-4 py-3">
                  <div>
                    <label htmlFor={`${control.id}_${key}`} className="text-sm font-medium">
                      {t(`mcpServers.toolCallRateLimits.${scope}Label`)}
                    </label>
                    <p className="mt-0.5 text-xs text-muted-foreground">
                      {t(`mcpServers.toolCallRateLimits.${scope}Description`)}
                    </p>
                  </div>
                  <RpmInput
                    id={`${control.id}_${key}`}
                    label={t(`mcpServers.toolCallRateLimits.${scope}Label`)}
                    value={draft[key]}
                    onChange={(value) => control.onChange({ ...draft, [key]: value })}
                    onBlur={control.onBlur}
                    invalid={control["aria-invalid"]}
                    describedBy={describedBy}
                  />
                </div>
              ))}
              <div className="space-y-3 px-4 py-3">
                <div className="flex items-center justify-between gap-3">
                  <div>
                    <p className="text-sm font-medium">{t("mcpServers.toolCallRateLimits.toolLabel")}</p>
                    <p className="mt-0.5 text-xs text-muted-foreground">
                      {t("mcpServers.toolCallRateLimits.toolDescription")}
                    </p>
                  </div>
                  <Button
                    type="button"
                    variant="outline"
                    size="sm"
                    onClick={() => control.onChange({ ...draft, tools: [...draft.tools, { name: "", rpm: "" }] })}
                  >
                    <Plus aria-hidden="true" />
                    {t("mcpServers.toolCallRateLimits.addTool")}
                  </Button>
                </div>
                {draft.tools.length === 0 ? (
                  <div className="flex items-center gap-2 rounded-md bg-muted/40 px-3 py-2 text-xs text-muted-foreground">
                    <Wrench aria-hidden="true" className="size-3.5 shrink-0" />
                    {t("mcpServers.toolCallRateLimits.noTools")}
                  </div>
                ) : (
                  draft.tools.map((tool, index) => (
                    <div key={index} className="flex flex-wrap items-center gap-2">
                      <Input
                        aria-label={t("mcpServers.toolCallRateLimits.toolName", { number: index + 1 })}
                        aria-invalid={control["aria-invalid"]}
                        aria-describedby={describedBy}
                        aria-required="true"
                        value={tool.name}
                        placeholder={t("mcpServers.toolCallRateLimits.toolPlaceholder")}
                        className="w-36 flex-1 bg-background font-mono text-sm"
                        onChange={(event) =>
                          control.onChange({
                            ...draft,
                            tools: draft.tools.map((entry, i) =>
                              i === index ? { ...entry, name: event.target.value } : entry,
                            ),
                          })
                        }
                        onBlur={control.onBlur}
                        autoFocus={!tool.name}
                      />
                      <RpmInput
                        id={`${control.id}_tool_${index}`}
                        required
                        label={t("mcpServers.toolCallRateLimits.toolRpm", { number: index + 1 })}
                        value={tool.rpm}
                        onChange={(value) =>
                          control.onChange({
                            ...draft,
                            tools: draft.tools.map((entry, i) => (i === index ? { ...entry, rpm: value } : entry)),
                          })
                        }
                        onBlur={control.onBlur}
                        invalid={control["aria-invalid"]}
                        describedBy={describedBy}
                      />
                      <Button
                        type="button"
                        variant="ghost"
                        size="icon-sm"
                        aria-label={t("mcpServers.toolCallRateLimits.removeTool", { number: index + 1 })}
                        onClick={() => control.onChange({ ...draft, tools: draft.tools.filter((_, i) => i !== index) })}
                      >
                        <X aria-hidden="true" />
                      </Button>
                    </div>
                  ))
                )}
              </div>
            </div>
            <p id={hintId} className="text-xs text-muted-foreground">
              {t("mcpServers.toolCallRateLimits.hint")}
            </p>
          </fieldset>
        );
      }}
    </McpFormField>
  );
};
