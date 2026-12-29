import type { ParseKeys } from "i18next";
import { getProviderSpecificFields } from "@/components/vector_store_providers";
import type { CreateVectorStoreFormValues } from "./schema";

export const asText = (value: unknown): string => (typeof value === "string" ? value : "");

export type CreateVectorStoreValidationError =
  | { kind: "warning"; key: "vectorStores.create.toasts.noDocuments" }
  | { kind: "warning"; key: "vectorStores.create.toasts.noProvider" }
  | { kind: "warning"; key: "vectorStores.create.toasts.fieldRequired"; fieldLabelKey: ParseKeys }
  | { kind: "warning"; key: "vectorStores.create.toasts.bucketTooShort" }
  | { kind: "warning"; key: "vectorStores.create.toasts.indexTooShort" }
  | { kind: "error"; key: "vectorStores.create.toasts.noAccessToken" };

export function validateCreateVectorStoreInput(
  values: CreateVectorStoreFormValues,
  documentCount: number,
  accessToken: string | null,
): CreateVectorStoreValidationError | null {
  if (documentCount === 0) {
    return { kind: "warning", key: "vectorStores.create.toasts.noDocuments" };
  }

  if (!values.provider) {
    return { kind: "warning", key: "vectorStores.create.toasts.noProvider" };
  }

  const requiredFields = getProviderSpecificFields(values.provider).filter((field) => field.required);
  for (const field of requiredFields) {
    if (!values.providerParams[field.name]) {
      return { kind: "warning", key: "vectorStores.create.toasts.fieldRequired", fieldLabelKey: field.label };
    }
  }

  if (values.provider === "s3_vectors") {
    const bucketName = asText(values.providerParams.vector_bucket_name);
    const indexName = asText(values.providerParams.index_name);
    if (bucketName && bucketName.length < 3) {
      return { kind: "warning", key: "vectorStores.create.toasts.bucketTooShort" };
    }
    if (indexName && indexName.length > 0 && indexName.length < 3) {
      return { kind: "warning", key: "vectorStores.create.toasts.indexTooShort" };
    }
  }

  if (!accessToken) {
    return { kind: "error", key: "vectorStores.create.toasts.noAccessToken" };
  }

  return null;
}

export function mapCreateVectorStoreIngestArgs(values: CreateVectorStoreFormValues) {
  return {
    provider: values.provider,
    vectorStoreName: values.name || undefined,
    vectorStoreDescription: values.description || undefined,
    providerParams: values.providerParams,
  };
}
