import { getGlobalLitellmHeaderName, getProxyBaseUrl } from "@/components/networking";
import { createApiClient } from "@/lib/http/client";
import type { components } from "@/lib/http/schema";

const apiClient = createApiClient({
  getBaseUrl: getProxyBaseUrl,
  getAuthHeaderName: getGlobalLitellmHeaderName,
});

export const uploadThemeImage = async (accessToken: string, file: File): Promise<string> => {
  const body = new FormData();
  body.append("file", file);
  const uploaded = await apiClient.post<components["schemas"]["UIThemeAssetUploadResponse"]>("/upload/ui_theme_asset", {
    accessToken,
    rawBody: body,
  });
  return uploaded.reference;
};

export const readImagePreview = (file: File): Promise<string> =>
  new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result));
    reader.onerror = () => reject(reader.error ?? new Error("Could not read the selected file"));
    reader.readAsDataURL(file);
  });
