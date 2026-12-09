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
