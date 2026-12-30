import type { ControlPlaneDataplaneInput } from "@/lib/http/controlPlane";
import type { ControlPlaneDataplaneFormValues } from "./schema";

const trim = (value: string) => value.trim();

export function mapControlPlaneDataplaneInput(values: ControlPlaneDataplaneFormValues): ControlPlaneDataplaneInput {
  if (!values.useServiceToken && !values.useOidc) {
    throw new Error("Configure at least one credential.");
  }
  return {
    name: trim(values.name) || null,
    url: trim(values.url),
    allow_insecure_http: values.http,
    service_token: values.useServiceToken ? { token: values.serviceToken } : null,
    oidc_exchange: values.useOidc
      ? {
          token_endpoint: trim(values.tokenEndpoint),
          client_id: trim(values.clientId),
          client_secret: values.clientSecret,
          audience: trim(values.audience) || null,
          scope: trim(values.scope) || null,
          profile: values.profile === "jwt_bearer_obo" ? "jwt_bearer_obo" : "rfc8693",
        }
      : null,
  };
}
