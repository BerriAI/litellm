import { describe, expect, it } from "vitest";

import { allowedDestination, dataOrigin, isDomain } from "./domains";

describe("artifact destinations", () => {
  it("keeps non-default HTTPS ports and normalizes default ports and trailing slashes", () => {
    expect(dataOrigin("https://data.example.org:443/")).toBe("https://data.example.org");
    expect(dataOrigin("https://data.example.org:8443")).toBe("https://data.example.org:8443");
  });

  it.each([
    "*",
    "https://*.example.org",
    "http://example.org",
    "example.org",
    "https://example.org/path",
    "https://example.org?x",
    "https://example.org#section",
    "https://user@example.org",
    "https://example.org:65536",
    "https://example.org:0",
    "https://example.org:*",
    "https://example.org; script-src *",
    "https://data.0xff",
  ])("rejects %s as an external data origin", (value) => {
    expect(dataOrigin(value)).toBeUndefined();
  });

  it("distinguishes an exact host, its subdomains, and unrelated hosts", () => {
    const exact = ["example.org"];
    const children = ["*.example.org"];
    expect(allowedDestination("https://EXAMPLE.org:443/path", exact)?.href).toBe("https://example.org/path");
    expect(allowedDestination("https://example.org", children)).toBeUndefined();
    expect(allowedDestination("https://a.example.org", exact)).toBeUndefined();
    expect(allowedDestination("https://a.b.example.org", children)?.hostname).toBe("a.b.example.org");
    expect(allowedDestination("https://otherimages.example.org", ["*.images.example.org"])).toBeUndefined();
    for (const url of ["https://a.example.org.example.net", "https://a.example.org:8080"]) {
      expect(allowedDestination(url, children)).toBeUndefined();
    }
    expect(allowedDestination("https://example.org", [])).toBeUndefined();
    expect(allowedDestination("https://example.org", ["*"])?.hostname).toBe("example.org");
  });

  it.each([
    "//example.org",
    "http://example.org",
    "https://",
    "https://user@example.org",
    "data:,hello",
    "#section",
    "javascript:void(0)",
  ])("rejects %s even with unrestricted links", (url) => {
    expect(allowedDestination(url, ["*"])).toBeUndefined();
  });

  it.each([
    "*",
    "example.org\n",
    "example.org; connect-src *",
    "https://example.org",
    "*.org",
    "example.*",
    "-example.org",
    "example.123",
    "example.0xff",
    "*.example.0x",
    "example.org:443",
  ])("rejects %s in the specific domains input and image policy", (pattern) => {
    expect(isDomain(pattern)).toBe(false);
  });
});
