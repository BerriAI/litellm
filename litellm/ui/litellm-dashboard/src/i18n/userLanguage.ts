import { apiClient } from "@/components/networking";

const PATH = "/management/v1/users/me/language";

type UserLanguage = { language: string | null };

export const getUserLanguage = (accessToken: string): Promise<UserLanguage> =>
  apiClient.get(PATH, { accessToken, signal: AbortSignal.timeout(10000) });

export const saveUserLanguage = (accessToken: string, language: string): Promise<UserLanguage> =>
  apiClient.put(PATH, { accessToken, body: { language }, signal: AbortSignal.timeout(10000) });
