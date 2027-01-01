import type { components } from "@/lib/http/schema";

export interface CloudZeroFormValues {
  api_key: string;
  connection_id: string;
  timezone: string;
}

export const EMPTY_CLOUDZERO_FORM_VALUES: CloudZeroFormValues = {
  api_key: "",
  connection_id: "",
  timezone: "",
};

export const CLOUDZERO_SERVER_FIELD_MAP: Readonly<Record<string, keyof CloudZeroFormValues>> = {
  api_key: "api_key",
  connection_id: "connection_id",
  timezone: "timezone",
};

export const buildCloudZeroCreatePayload = (
  values: CloudZeroFormValues,
): components["schemas"]["CloudZeroInitRequest"] => ({
  api_key: values.api_key,
  connection_id: values.connection_id,
  timezone: values.timezone || "UTC",
});

export const buildCloudZeroUpdatePayload = (
  values: CloudZeroFormValues,
): components["schemas"]["CloudZeroSettingsUpdate"] => ({
  connection_id: values.connection_id,
  timezone: values.timezone || "UTC",
  ...(values.api_key && { api_key: values.api_key }),
});
