import { describe, expect, it } from "vitest";

import { isGatewayUrl, policyJson, type RolloutSettings } from "./rolloutPolicy";

const settings: RolloutSettings = {
  gatewayUrl: "https://gateway.example.com",
  signIn: "sso",
  lockConnection: true,
  connectCopilotSeat: false,
  hideModelsOutsideGateway: true,
  organization: "",
};

describe("policyJson", () => {
  it("writes every setting under the key the extension reads", () => {
    const expected = {
      "litellm.gatewayUrl": "https://gateway.example.com",
      "litellm.signIn": "key",
      "litellm.lockConnection": true,
      "litellm.connectCopilotSeat": false,
      "litellm.hideModelsOutsideGateway": true,
    };
    expect(JSON.parse(policyJson({ ...settings, signIn: "key" }))).toEqual(expected);
  });

  it("adds the organization only when it has text, trimmed", () => {
    expect(JSON.parse(policyJson({ ...settings, organization: "   " }))).not.toHaveProperty(["litellm.organization"]);
    expect(JSON.parse(policyJson({ ...settings, organization: "  Platform team " }))).toMatchObject({
      "litellm.organization": "Platform team",
    });
  });

  it("drops whitespace around the gateway URL so the extension accepts it", () => {
    expect(JSON.parse(policyJson({ ...settings, gatewayUrl: " https://gw.example.com \n" }))).toMatchObject({
      "litellm.gatewayUrl": "https://gw.example.com",
    });
  });
});

describe("isGatewayUrl", () => {
  it.each([
    "https://gateway.example.com",
    "http://127.0.0.1:4000",
    " https://gw.example.com/v1/ \n",
    "https://gw.example.com:8443/litellm",
    "http://[::1]:4000",
    "http://litellm_proxy:4000",
  ])("accepts %j, an http or https URL", (value) => {
    expect(isGatewayUrl(value)).toBe(true);
  });

  it.each([
    "",
    "   ",
    "gateway.example.com",
    "ftp://gateway.example.com",
    "javascript:alert(1)",
    "https:///v1",
    "https://litellm .example.com",
    "https://litellm%20.example.com",
    "https://user:pass@gateway.example.com",
    "https://gateway.example.com:99999",
    "https://bücher.example.com",
  ])("rejects %j, which would leave every extension refusing the policy", (value) => {
    expect(isGatewayUrl(value)).toBe(false);
  });
});
