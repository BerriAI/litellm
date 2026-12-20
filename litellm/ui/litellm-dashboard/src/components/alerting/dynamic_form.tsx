import React from "react";
import { useTranslation } from "react-i18next";
import { CircleCheck, Trash2 } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Switch } from "@/components/ui/switch";
import { TableCell, TableRow } from "@/components/ui/table";
import { useZodForm } from "@/lib/forms/useZodForm";
import { isEmptyAlertingSubmission } from "./mapper";
import { alertingFormSchema, type AlertingFormValues } from "./schema";

interface AlertingSetting {
  field_name: string;
  field_description: string;
  field_type: string;
  field_value: any;
  stored_in_db: boolean | null;
  source?: string | null;
  premium_field: boolean;
}

interface DynamicFormProps {
  alertingSettings: AlertingSetting[];
  handleInputChange: (fieldName: string, newValue: any) => void;
  handleResetField: (fieldName: string, index: number) => void;
  handleSubmit: (formValues: Record<string, any>) => void;
  premiumUser: boolean;
}

const DynamicForm: React.FC<DynamicFormProps> = ({
  alertingSettings,
  handleInputChange,
  handleResetField,
  handleSubmit,
  premiumUser,
}) => {
  const { t } = useTranslation();
  const form = useZodForm(alertingFormSchema, { defaultValues: {} });

  const onFinish = (formData: AlertingFormValues) => {
    if (!isEmptyAlertingSubmission(formData)) {
      handleSubmit(formData);
    }
  };

  const handleNumericChange = (setting: AlertingSetting, raw: string) => {
    form.setValue(setting.field_name, raw);
    handleInputChange(setting.field_name, raw === "" ? null : Number(raw));
  };

  const handleTextChange = (setting: AlertingSetting, event: React.ChangeEvent<HTMLInputElement>) => {
    form.setValue(setting.field_name, event.target.value);
    handleInputChange(setting.field_name, event);
  };

  const handleToggle = (setting: AlertingSetting, checked: boolean) => {
    form.setValue(setting.field_name, checked);
    handleInputChange(setting.field_name, checked);
  };

  const renderControl = (setting: AlertingSetting) => {
    if (setting.field_type === "Integer" || setting.field_type === "Float") {
      return (
        <Input
          type="number"
          step={setting.field_type === "Integer" ? 1 : "any"}
          value={setting.field_value ?? ""}
          onChange={(event) => handleNumericChange(setting, event.target.value)}
        />
      );
    }
    if (setting.field_type === "Boolean") {
      return (
        <Switch
          aria-label={setting.field_name}
          checked={setting.field_value}
          onCheckedChange={(checked) => handleToggle(setting, checked)}
        />
      );
    }
    return <Input value={setting.field_value ?? ""} onChange={(event) => handleTextChange(setting, event)} />;
  };

  const renderStorageBadge = (setting: AlertingSetting) => {
    if (setting.stored_in_db === true) {
      return (
        <Badge variant="secondary">
          <CircleCheck />
          {t("loggingAndAlerts.alerting.storage.inDb")}
        </Badge>
      );
    }
    if (setting.source === "default") {
      return <Badge variant="outline">{t("loggingAndAlerts.alerting.storage.default")}</Badge>;
    }
    if (setting.stored_in_db === false && setting.source !== "unset") {
      return <Badge variant="outline">{t("loggingAndAlerts.alerting.storage.inConfig")}</Badge>;
    }
    return <Badge variant="outline">{t("loggingAndAlerts.alerting.storage.notSet")}</Badge>;
  };

  return (
    <form onSubmit={form.handleSubmit(onFinish)} noValidate>
      {alertingSettings.map((value, index) => (
        <TableRow key={index}>
          <TableCell>
            <p className="text-sm">{value.field_name}</p>
            <p className="mt-1 text-[0.65rem] italic text-muted-foreground">{value.field_description}</p>
          </TableCell>
          {value.premium_field && !premiumUser ? (
            <TableCell>
              <Button className="flex items-center justify-center">
                <a href="https://forms.gle/W3U4PZpJGFHWtHyA9" target="_blank">
                  {t("loggingAndAlerts.alerting.enterpriseFeature")}
                </a>
              </Button>
            </TableCell>
          ) : (
            <TableCell>{renderControl(value)}</TableCell>
          )}
          <TableCell>{renderStorageBadge(value)}</TableCell>
          <TableCell>
            <Button
              type="button"
              variant="ghost"
              size="icon-sm"
              aria-label={t("loggingAndAlerts.alerting.resetField", { field: value.field_name })}
              onClick={() => handleResetField(value.field_name, index)}
              className="text-destructive"
            >
              <Trash2 className="size-5" />
            </Button>
          </TableCell>
        </TableRow>
      ))}
      <div>
        <Button type="submit">{t("loggingAndAlerts.alerting.submit")}</Button>
      </div>
    </form>
  );
};

export default DynamicForm;
