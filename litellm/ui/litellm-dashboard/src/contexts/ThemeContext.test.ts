import { describe, expect, it, vi } from "vitest";

vi.mock("@/components/networking", () => ({ getProxyBaseUrl: () => "/gateway" }));

import { isUploadedThemeImage, resolveThemeImages } from "./ThemeContext";

const DIGEST = "0123456789abcdef".repeat(4);
const REFERENCE = `litellm-ui-asset://${DIGEST}`;

describe("resolveThemeImages", () => {
  it("serves uploaded images from the proxy with the image digest as a cache key", () => {
    const settings = {
      values: { logo_url: REFERENCE, logo_url_dark: REFERENCE, favicon_url: REFERENCE },
      logo_url_via_proxy: true,
      logo_url_dark_via_proxy: true,
      favicon_url_via_proxy: true,
    };

    const images = resolveThemeImages(settings, "/gateway");

    expect(images).toEqual({
      logoUrl: `/gateway/get_image?v=${DIGEST}`,
      logoUrlDark: `/gateway/get_image?theme=dark&v=${DIGEST}`,
      faviconUrl: `/gateway/get_favicon?v=${DIGEST}`,
    });
  });

  it("keeps hosted urls and deployment-path logos exactly as before", () => {
    const images = resolveThemeImages(
      {
        values: {
          logo_url: null,
          logo_url_dark: "https://cdn.example.com/dark.png",
          favicon_url: "https://cdn.example.com/fav.ico",
        },
        logo_url_via_proxy: true,
      },
      null,
    );

    expect(images).toEqual({
      logoUrl: "/get_image",
      logoUrlDark: "https://cdn.example.com/dark.png",
      faviconUrl: "https://cdn.example.com/fav.ico",
    });
  });
});

describe("isUploadedThemeImage", () => {
  it.each([
    [REFERENCE, true],
    [`litellm-ui-asset://${DIGEST.toUpperCase()}`, false],
    [`litellm-ui-asset://${DIGEST.slice(1)}`, false],
    [`https://example.com/${REFERENCE}`, false],
    ["https://example.com/logo.png", false],
    ["", false],
    [null, false],
    [undefined, false],
  ])("treats %s as uploaded=%s", (value, expected) => {
    expect(isUploadedThemeImage(value)).toBe(expected);
  });
});
