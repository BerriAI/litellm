import { describe, expect, it } from "vitest";
import { mapControlPlaneDataplaneInput } from "./mapper";
import { defaultDataplaneFormValues } from "./schema";

describe("mapControlPlaneDataplaneInput", () => {
  it("throws when neither credential mode is enabled", () => {
    const values = {
      ...defaultDataplaneFormValues(),
      url: "https://east.example.com",
      useServiceToken: false,
      useOidc: false,
    };

    expect(() => mapControlPlaneDataplaneInput(values)).toThrow("Configure at least one credential.");
  });

  it("maps service token credentials and trims name and url", () => {
    const values = {
      ...defaultDataplaneFormValues(),
      name: "  East  ",
      url: "  https://east.example.com  ",
      http: false,
      useServiceToken: true,
      serviceToken: "  untouched-token  ",
      useOidc: false,
    };
    const expected = {
      name: "East",
      url: "https://east.example.com",
      allow_insecure_http: false,
      service_token: { token: "  untouched-token  " },
      oidc_exchange: null,
    };

    expect(mapControlPlaneDataplaneInput(values)).toEqual(expected);
  });

  it("maps oidc exchange credentials with trimmed fields and null optional values", () => {
    const values = {
      ...defaultDataplaneFormValues(),
      name: "   ",
      url: "http://west.internal",
      http: true,
      useServiceToken: false,
      useOidc: true,
      tokenEndpoint: "  https://idp.example.com/token  ",
      clientId: "  cp-client  ",
      clientSecret: "  oidc-value  ",
      audience: "   ",
      scope: "  proxy:write  ",
      profile: "jwt_bearer_obo" as const,
    };
    const expected = {
      name: null,
      url: "http://west.internal",
      allow_insecure_http: true,
      service_token: null,
      oidc_exchange: {
        token_endpoint: "https://idp.example.com/token",
        client_id: "cp-client",
        client_secret: "  oidc-value  ",
        audience: null,
        scope: "proxy:write",
        profile: "jwt_bearer_obo",
      },
    };

    expect(mapControlPlaneDataplaneInput(values)).toEqual(expected);
  });
});

describe("defaultDataplaneFormValues", () => {
  it("hydrates edit defaults from an existing dataplane", () => {
    const plane = {
      id: "west",
      name: "West",
      url: "http://west.internal",
      source: "runtime" as const,
      credentials: ["oidc_exchange" as const],
    };
    const expected = {
      id: "west",
      name: "West",
      url: "http://west.internal",
      http: true,
      useServiceToken: false,
      serviceToken: "",
      useOidc: true,
      tokenEndpoint: "",
      clientId: "",
      clientSecret: "",
      audience: "",
      scope: "",
      profile: "rfc8693",
    };

    expect(defaultDataplaneFormValues(plane)).toEqual(expected);
  });
});
