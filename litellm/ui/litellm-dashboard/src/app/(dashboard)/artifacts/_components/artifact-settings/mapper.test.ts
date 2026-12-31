import { describe, expect, it } from "vitest";

import type { ArtifactDomains } from "../../api";
import { parseDomains, toArtifactSettingsForm, toChangedDomains } from "./mapper";

const policy: ArtifactDomains = {
  allowed_link_domains: ["*"],
  allowed_image_domains: ["images.example.com", "cdn.example.com"],
  allowed_data_origins: [],
};

describe("artifact settings mapper", () => {
  it("shows each saved list as its mode and one entry per line", () => {
    expect(toArtifactSettingsForm(policy)).toEqual({
      links: { mode: "any", text: "" },
      images: { mode: "specific", text: "images.example.com\ncdn.example.com" },
      data: { mode: "off", text: "" },
    });
  });

  it("has nothing to save until a field differs from the saved policy", () => {
    expect(toChangedDomains(toArtifactSettingsForm(policy), policy, [])).toEqual({});
  });

  it("sends only the changed list, lowercased and without repeats", () => {
    const values = toArtifactSettingsForm(policy);
    const images = { mode: "specific" as const, text: " CDN.example.com, cdn.example.com\nimages.example.com " };
    expect(toChangedDomains({ ...values, images }, policy, [])).toEqual({
      allowed_image_domains: ["cdn.example.com", "images.example.com"],
    });
  });

  it("blocks the save while an editable list is invalid but ignores one managed by config", () => {
    const values = {
      ...toArtifactSettingsForm(policy),
      links: { mode: "off" as const, text: "" },
      images: { mode: "specific" as const, text: "not a domain" },
    };
    expect(toChangedDomains(values, policy, [])).toBeNull();
    expect(toChangedDomains(values, policy, ["allowed_image_domains"])).toEqual({ allowed_link_domains: [] });
  });

  it("allows any domain for links only and caps a list at 100 entries", () => {
    const hosts = (count: number) => Array.from({ length: count }, (_, index) => `h${index}.example.com`).join("\n");
    expect(parseDomains("links", { mode: "any", text: "" })).toEqual(["*"]);
    expect(parseDomains("images", { mode: "any", text: "" })).toBeNull();
    expect(parseDomains("links", { mode: "specific", text: hosts(100) })).toHaveLength(100);
    expect(parseDomains("links", { mode: "specific", text: hosts(101) })).toBeNull();
  });
});
