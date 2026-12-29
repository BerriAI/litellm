import { describe, expect, it } from "vitest";

import { parseGatewayUrls, selectedGatewayUrlIndex } from "./gatewayUrls";

const us = { name: "US", url: "https://us.example.com" };
const eu = { name: "EU", url: "https://eu.example.com" };

describe("parseGatewayUrls", () => {
  it.each([[undefined], [{}], [{ gateway_urls: null }], [{ gateway_urls: "https://us.example.com" }]])(
    "returns no entries for %j",
    (values) => {
      expect(parseGatewayUrls(values)).toEqual([]);
    },
  );

  it.each([
    { name: " ", url: "https://ap.example.com" },
    { name: "AP", url: "ap.example.com" },
    { name: "AP", url: "https:ap.example.com" },
    { name: "AP", url: "javascript:alert(1)" },
    { name: "AP", url: "https://ap.example.com,https://in.example.com" },
    { name: "AP", url: "https://user@ap.example.com" },
    { name: "AP", url: "https://ap.example.com?region=ap" },
    { name: "AP", url: "https://ap.example.com:port" },
    { name: "AP" },
  ])("drops the invalid entry %j and keeps the valid ones in order", (invalid) => {
    expect(parseGatewayUrls({ gateway_urls: [us, invalid, eu] })).toEqual([us, eu]);
  });
});

describe("selectedGatewayUrlIndex", () => {
  it("prefers the pick, then the current URL, then the first entry", () => {
    expect(selectedGatewayUrlIndex([us, eu], us, eu.url)).toBe(0);
    expect(selectedGatewayUrlIndex([us, eu], null, eu.url)).toBe(1);
    expect(selectedGatewayUrlIndex([us, eu], null, "https://admin.example.com")).toBe(0);
  });

  it("follows the picked region when the list is reordered and resets when it is removed", () => {
    expect(selectedGatewayUrlIndex([eu, us], us, eu.url)).toBe(1);
    expect(selectedGatewayUrlIndex([eu], us, "https://admin.example.com")).toBe(0);
  });
});
