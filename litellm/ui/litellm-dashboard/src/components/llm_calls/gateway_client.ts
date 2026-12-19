import OpenAI, { type ClientOptions } from "openai";
import { getGatewayBaseUrl } from "@/components/networking";
import { assertRequestAllowed, getAuthHeaderName, guardedFetch } from "@/lib/http/runtime";

type GatewayClientOptions = Pick<ClientOptions, "baseURL" | "defaultHeaders" | "fetch" | "maxRetries" | "timeout"> & {
  accessToken: string;
};

export function createGatewayClient({ accessToken, ...options }: GatewayClientOptions): OpenAI {
  const authHeader = getAuthHeaderName();
  const fetchImpl = options.fetch;
  const config: ClientOptions = {
    ...options,
    fetch: fetchImpl
      ? (input, init) => {
          assertRequestAllowed();
          return fetchImpl(input, init);
        }
      : guardedFetch,
    apiKey: accessToken,
    baseURL: options.baseURL || getGatewayBaseUrl(),
    dangerouslyAllowBrowser: true,
    defaultHeaders: {
      Authorization: null,
      [authHeader]: `Bearer ${accessToken}`,
      ...options.defaultHeaders,
    },
  };
  return new OpenAI.OpenAI(config);
}
