import type { AlertingFormValues } from "./schema";

interface AlertingSettingValue {
  field_name: string;
  field_value: unknown;
}

export const isEmptyAlertingSubmission = (formData: AlertingFormValues) =>
  Object.values(formData).every((value) => {
    if (typeof value === "boolean") {
      return false;
    }
    return value === "" || value === null || value === undefined;
  });

export const toAlertingWrites = (
  formValues: Record<string, unknown>,
  settings: AlertingSettingValue[],
  resetFields: ReadonlySet<string> = new Set(),
) => {
  const currentValues = Object.fromEntries(
    settings
      .filter(
        (setting) =>
          !resetFields.has(setting.field_name) &&
          setting.field_value != null &&
          setting.field_value !== "",
      )
      .map((setting) => [setting.field_name, setting.field_value]),
  );
  const { slack_alerting: slackAlerting, ...submittedArgs } = { ...formValues, ...currentValues };
  const alertingArgs = Object.fromEntries(
    Object.entries(submittedArgs).filter(
      ([fieldName, value]) =>
        !resetFields.has(fieldName) && value != null && value !== "",
    ),
  );
  return { alertingArgs, slackAlerting };
};
