import { lookup } from "node:dns/promises";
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

export type HostResolver = (host: string) => Promise<readonly string[]>;

export class ConfigError extends Error {}

export const resolveAllAddresses: HostResolver = async (host) => (await lookup(host, { all: true })).map((entry) => entry.address);

const isLoopbackAddress = (address: string): boolean => {
  const mapped = address.toLowerCase().startsWith("::ffff:") ? address.slice(7) : address;
  if (isIP(mapped) === 4) {
    return mapped.split(".")[0] === "127";
  }
  return isIP(mapped) === 6 && mapped === "::1";
};

const isLoopbackHost = async (hostname: string, resolve: HostResolver): Promise<boolean> => {
  const host = hostname.startsWith("[") ? hostname.slice(1, -1) : hostname;
  if (isIP(host) !== 0) {
    return isLoopbackAddress(host);
  }
  const addresses = await resolve(host).catch(() => []);
  return addresses.length > 0 && addresses.every(isLoopbackAddress);
};

export const parseBaseUrl = async (raw: unknown, resolve: HostResolver): Promise<URL> => {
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
  if (!(await isLoopbackHost(url.hostname, resolve))) {
    throw new ConfigError("litellm.baseUrl uses plain http to a host that is not loopback. Use https");
  }
  return url;
};

export const loadGatewayConfig = async (
  settings: SettingsReader,
  secrets: SecretReader,
  resolve: HostResolver = resolveAllAddresses,
): Promise<GatewayConfig> => {
  const baseUrl = await parseBaseUrl(settings.get(BASE_URL_SETTING), resolve);
  const apiKey = (await secrets.get(API_KEY_SECRET))?.trim();
  if (apiKey === undefined || apiKey === "") {
    throw new ConfigError('No API key is stored. Run "LiteLLM: Set API Key"');
  }
  return { baseUrl, apiKey };
};

export const endpoint = (config: GatewayConfig, path: string): URL => {
  const base = config.baseUrl.href.endsWith("/") ? config.baseUrl.href : `${config.baseUrl.href}/`;
  return new URL(path.replace(/^\//, ""), base);
};
