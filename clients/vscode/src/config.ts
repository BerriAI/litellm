import { isIP } from "node:net";

export const API_KEY_SECRET = "litellm.apiKey";
export const BASE_URL_SETTING = "baseUrl";

export interface GatewayConfig {
  readonly baseUrl: URL;
  readonly apiKey: string;
}

export interface SecretReader {
  get(key: string): PromiseLike<string | undefined>;
}

export interface SettingsReader {
  get(key: string): unknown;
}

export class ConfigError extends Error {}

const isLoopbackAddress = (address: string): boolean => {
  const mapped = address.toLowerCase().startsWith("::ffff:") ? address.slice(7) : address;
  if (isIP(mapped) === 4) {
    return mapped.split(".")[0] === "127";
  }
  return isIP(mapped) === 6 && mapped === "::1";
};

const isLoopbackHost = (hostname: string): boolean => {
  const host = hostname.startsWith("[") ? hostname.slice(1, -1) : hostname;
  return host.toLowerCase() === "localhost" || (isIP(host) !== 0 && isLoopbackAddress(host));
};

export const parseBaseUrl = (raw: unknown): URL => {
  if (typeof raw !== "string" || raw.trim() === "") {
    throw new ConfigError("litellm.baseUrl is not set");
  }
  const trimmed = raw.trim();
  if (!URL.canParse(trimmed)) {
    throw new ConfigError("litellm.baseUrl is not a valid URL");
  }
  const url = new URL(trimmed);
  if (url.username !== "" || url.password !== "") {
    throw new ConfigError("litellm.baseUrl must not contain credentials");
  }
  if (url.protocol === "https:") {
    return url;
  }
  if (url.protocol !== "http:") {
    throw new ConfigError("litellm.baseUrl must use https, or http for a loopback host");
  }
  if (!isLoopbackHost(url.hostname)) {
    throw new ConfigError("litellm.baseUrl uses plain http to a host that is not loopback. Use https");
  }
  return url;
};

export interface SettingInspection {
  readonly defaultValue?: unknown;
  readonly globalValue?: unknown;
  readonly workspaceValue?: unknown;
  readonly workspaceFolderValue?: unknown;
}

export const applicationSetting = (inspection: SettingInspection | undefined): unknown => inspection?.globalValue ?? inspection?.defaultValue;

export const encodeStoredKey = (origin: string, key: string): string => JSON.stringify({ origin, key });

const decodeStoredKey = (stored: string | undefined): { readonly origin: string; readonly key: string } | undefined => {
  if (stored === undefined) {
    return undefined;
  }
  try {
    const parsed: unknown = JSON.parse(stored);
    if (typeof parsed === "object" && parsed !== null && "origin" in parsed && "key" in parsed && typeof parsed.origin === "string" && typeof parsed.key === "string") {
      return { origin: parsed.origin, key: parsed.key.trim() };
    }
  } catch {
    return undefined;
  }
  return undefined;
};

export const loadGatewayConfig = async (settings: SettingsReader, secrets: SecretReader): Promise<GatewayConfig> => {
  const baseUrl = parseBaseUrl(settings.get(BASE_URL_SETTING));
  const stored = decodeStoredKey(await secrets.get(API_KEY_SECRET));
  if (stored === undefined || stored.key === "") {
    throw new ConfigError('No API key is stored. Run "LiteLLM: Set API Key"');
  }
  if (stored.origin !== baseUrl.origin) {
    throw new ConfigError('The stored API key was entered for a different gateway. Run "LiteLLM: Set API Key"');
  }
  return { baseUrl, apiKey: stored.key };
};

export const endpoint = (config: GatewayConfig, path: string): URL => {
  const base = config.baseUrl.href.endsWith("/") ? config.baseUrl.href : `${config.baseUrl.href}/`;
  return new URL(path.replace(/^\//, ""), base);
};
