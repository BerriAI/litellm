import React from "react";
import type { TFunction } from "i18next";
import { useTranslation } from "react-i18next";
import { Input } from "@/components/ui/input";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Textarea } from "@/components/ui/textarea";
import { FieldGroup } from "@/components/ui/field";
import { AgentCreateInfo, AgentCredentialFieldMetadata } from "@/components/networking";
import { PasswordInput } from "@/components/shared/PasswordInput";
import i18n from "@/i18n/i18n";
import { AGENT_FORM_CONFIG, applyKillSwitchToPayload } from "./agent_config";
import CostConfigFields, { COST_FIELD_NAMES } from "./cost_config_fields";
import KillSwitchFormFields from "./KillSwitchFormFields";
import { KILL_SWITCH_PANEL_KEY, type KillSwitchConfig } from "./kill_switch_config";
import {
  AgentFormField,
  AgentFormPanel,
  AgentRequestPayload,
  AgentFormValues,
  CollapsiblePanelsState,
  labelWithHint,
} from "./AgentFormKit";

interface DynamicAgentFormFieldsProps {
  agentTypeInfo: AgentCreateInfo;
  panels: CollapsiblePanelsState;
  proposalFields?: "name" | "nameAndDescription";
}

export const unmountedDynamicFieldNames = (mountedPanels: readonly string[]): readonly string[] => [
  ...(mountedPanels.includes(AGENT_FORM_CONFIG.cost.key) ? [] : COST_FIELD_NAMES),
  ...(mountedPanels.includes(KILL_SWITCH_PANEL_KEY) ? [] : ["kill_switch"]),
];

// A field's validation_pattern is server-supplied metadata; if it's ever not a valid regex, skip
// validation rather than throwing during render and taking the whole form down with it.
const buildValidationPatternRule = (
  field: AgentCredentialFieldMetadata,
  t: TFunction,
): { value: RegExp; message: string } | undefined => {
  if (!field.validation_pattern) return undefined;
  try {
    return {
      value: new RegExp(field.validation_pattern),
      message: field.validation_message || t("agents.dynamicFields.errors.malformed", { field: field.label }),
    };
  } catch {
    return undefined;
  }
};

const CredentialField = ({ field }: { field: AgentCredentialFieldMetadata }) => {
  const { t } = useTranslation();
  const patternRule = buildValidationPatternRule(field, t);
  return (
    <AgentFormField
      name={field.key}
      label={field.tooltip ? labelWithHint(field.label, field.tooltip) : field.label}
      defaultValue={field.default_value ?? undefined}
      rules={{
        ...(field.required ? { required: t("agents.dynamicFields.errors.enterField", { field: field.label }) } : {}),
        ...(patternRule ? { pattern: patternRule } : {}),
      }}
    >
      {({ value, onChange, ref, ...control }) => {
        const text = typeof value === "string" ? value : "";
        if (field.field_type === "password") {
          return (
            <PasswordInput
              {...control}
              value={typeof value === "string" ? value : ""}
              onChange={onChange}
              ref={ref}
              placeholder={field.placeholder || ""}
            />
          );
        }
        if (field.field_type === "textarea") {
          return (
            <Textarea
              {...control}
              ref={ref}
              rows={3}
              placeholder={field.placeholder || ""}
              value={text}
              onChange={onChange}
            />
          );
        }
        if (field.field_type === "select" && field.options) {
          return (
            <Select value={text || null} onValueChange={onChange}>
              <SelectTrigger {...control} className="w-full">
                <SelectValue placeholder={field.placeholder || ""} />
              </SelectTrigger>
              <SelectContent>
                {field.options.map((option) => (
                  <SelectItem key={option} value={option} title={option}>
                    {option}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          );
        }
        return <Input {...control} ref={ref} placeholder={field.placeholder || ""} value={text} onChange={onChange} />;
      }}
    </AgentFormField>
  );
};

const DynamicAgentFormFields: React.FC<DynamicAgentFormFieldsProps> = ({ agentTypeInfo, panels, proposalFields }) => (
  <>
    <FieldGroup className="mb-4">
      <AgentFormField
        name="agent_name"
        label={labelWithHint(
          i18n.t("agents.dynamicFields.agentName.label"),
          i18n.t("agents.dynamicFields.agentName.hint"),
        )}
        rules={{ required: i18n.t("agents.dynamicFields.agentName.required") }}
      >
        {({ value, onChange, ref, ...control }) => (
          <Input
            {...control}
            ref={ref}
            placeholder={i18n.t("agents.dynamicFields.agentName.placeholder")}
            value={typeof value === "string" ? value : ""}
            onChange={onChange}
          />
        )}
      </AgentFormField>

      {proposalFields !== "name" && (
        <AgentFormField
          name="description"
          label={labelWithHint(
            i18n.t("agents.dynamicFields.description.label"),
            i18n.t("agents.dynamicFields.description.hint"),
          )}
        >
          {({ value, onChange, ref, ...control }) => (
            <Textarea
              {...control}
              ref={ref}
              rows={2}
              placeholder={i18n.t("agents.dynamicFields.description.placeholder")}
              value={typeof value === "string" ? value : ""}
              onChange={onChange}
            />
          )}
        </AgentFormField>
      )}

      {!proposalFields &&
        agentTypeInfo.credential_fields.map((field) => <CredentialField key={field.key} field={field} />)}
    </FieldGroup>

    {!proposalFields && (
      <div className="mb-4 rounded-md border border-border px-4">
        <AgentFormPanel
          panelKey={AGENT_FORM_CONFIG.cost.key}
          title={i18n.t(AGENT_FORM_CONFIG.cost.titleKey)}
          panels={panels}
        >
          <CostConfigFields />
        </AgentFormPanel>
        <AgentFormPanel
          panelKey={KILL_SWITCH_PANEL_KEY}
          title={i18n.t("agents.dynamicFields.killSwitch")}
          panels={panels}
        >
          <KillSwitchFormFields />
        </AgentFormPanel>
      </div>
    )}
  </>
);

export const buildDynamicAgentData = (
  values: AgentFormValues,
  agentTypeInfo: AgentCreateInfo,
  existingAgent?: { kill_switch?: KillSwitchConfig | null },
): AgentRequestPayload => {
  const litellmParams: Record<string, unknown> = {
    ...(agentTypeInfo.litellm_params_template || {}),
  };

  for (const field of agentTypeInfo.credential_fields) {
    const value = values[field.key];
    if (value && field.include_in_litellm_params !== false) {
      litellmParams[field.key] = value;
    }
  }

  if (values.cost_per_query) {
    litellmParams.cost_per_query = parseFloat(String(values.cost_per_query));
  }
  if (values.input_cost_per_token) {
    litellmParams.input_cost_per_token = parseFloat(String(values.input_cost_per_token));
  }
  if (values.output_cost_per_token) {
    litellmParams.output_cost_per_token = parseFloat(String(values.output_cost_per_token));
  }

  if (agentTypeInfo.model_template) {
    litellmParams.model = agentTypeInfo.credential_fields.reduce((model, field) => {
      const placeholder = `{${field.key}}`;
      const value = values[field.key];
      return model.includes(placeholder) && value ? model.replace(placeholder, String(value)) : model;
    }, agentTypeInfo.model_template);
  }

  const agentData: AgentRequestPayload = {
    agent_name: values.agent_name,
    agent_card_params: {
      protocolVersion: "1.0",
      name: values.display_name || values.agent_name,
      description: values.description || `${agentTypeInfo.agent_type_display_name} agent`,
      url: values.api_base || "",
      version: "1.0.0",
      defaultInputModes: ["text"],
      defaultOutputModes: ["text"],
      capabilities: {
        streaming: true,
      },
      skills: [
        {
          id: "chat",
          name: "Chat",
          description: "General chat capability",
          tags: ["chat", "conversation"],
        },
      ],
    },
    litellm_params: litellmParams,
  };

  if (values.tpm_limit != null) agentData.tpm_limit = values.tpm_limit;
  if (values.rpm_limit != null) agentData.rpm_limit = values.rpm_limit;
  if (values.session_tpm_limit != null) agentData.session_tpm_limit = values.session_tpm_limit;
  if (values.session_rpm_limit != null) agentData.session_rpm_limit = values.session_rpm_limit;

  applyKillSwitchToPayload(agentData, values.kill_switch, existingAgent);

  return agentData;
};

export default DynamicAgentFormFields;
