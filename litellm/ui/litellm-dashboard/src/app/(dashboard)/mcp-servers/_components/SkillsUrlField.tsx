import { Info } from "lucide-react";
import React from "react";
import { useTranslation } from "react-i18next";
import { SimpleTooltip } from "@/components/ui/tooltip";
import { Input } from "@/components/ui/input";
import { McpFormField as MountedFormField } from "./McpFormField";
import { isSkillsUrl, textControl } from "./mcpFieldRules";

/** Link to the Agent Skills an OpenAPI server serves next to its tools. */
const SkillsUrlField: React.FC = () => {
  const { t } = useTranslation();

  return (
    <MountedFormField
      label={
        <span className="text-sm font-medium text-foreground flex items-center">
          {t("mcpServers.skillsUrlField.label")}
          <SimpleTooltip content={t("mcpServers.skillsUrlField.tooltip")}>
            <Info className="ml-2 size-4 text-info hover:text-info/80 cursor-help" />
          </SimpleTooltip>
        </span>
      }
      name="skills_url"
      rules={{ validate: { url: (value) => isSkillsUrl(value) || t("mcpServers.skillsUrlField.invalid") } }}
    >
      {(control) => (
        <Input
          {...textControl(control)}
          placeholder="https://github.com/your-org/your-repo/tree/main/skills"
          className="rounded-lg border-border focus:border-info focus:ring-ring"
        />
      )}
    </MountedFormField>
  );
};

export default SkillsUrlField;
