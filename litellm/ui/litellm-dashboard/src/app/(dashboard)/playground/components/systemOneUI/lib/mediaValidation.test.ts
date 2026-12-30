import { describe, expect, it } from "vitest";
import {
  decodedDataUrlBytes,
  imageMediaType,
  MAX_AUDIO_CLIPS,
  MAX_VIDEO_CLIPS,
  resolveImageLimits,
  validateAudioClips,
  validateImages,
  validateVideoClips,
} from "./mediaValidation";

const PNG_DATA_URL =
  "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+X2dIAAAAASUVORK5CYII=";
const GIF_DATA_URL = "data:image/gif;base64,R0lGODlhAQABAAAAACw=";
const AUDIO_DATA_URL = "data:audio/wav;base64,UklGRiQAAABXQVZF";
const VIDEO_DATA_URL = "data:video/mp4;base64,AAAAIGZ0eXBpc29t";

describe("mediaValidation", () => {
  it("resolves provider image limits and intersects multiple providers to the strictest bounds", () => {
    const cloudflare = resolveImageLimits(["cloudflare"]);
    expect(cloudflare.maxImages).toBe(4);
    expect(cloudflare.maxImageBytes).toBe(4 * 1024 * 1024);
    expect(cloudflare.maxTotalImageBytes).toBe(8 * 1024 * 1024);
    expect(cloudflare.imageMediaTypes).toEqual(["image/png", "image/jpeg", "image/jpg", "image/webp"]);

    const combined = resolveImageLimits(["cloudflare", "typesafe"]);
    expect(combined.maxImages).toBe(4);
    expect(combined.imageMediaTypes).toEqual(["image/png", "image/jpeg", "image/jpg"]);
  });

  it("extracts image media types and computes decoded byte lengths for data URLs", () => {
    expect(imageMediaType(PNG_DATA_URL)).toBe("image/png");
    expect(imageMediaType("https://example.com/photo.png")).toBeUndefined();
    expect(decodedDataUrlBytes("data:image/png;base64,AAAA")).toBe(3);
    expect(decodedDataUrlBytes("https://example.com/photo.png")).toBe(0);
  });

  it("rejects unsupported image types, invalid URLs, excessive counts, and oversized images", () => {
    const cloudflare = resolveImageLimits(["cloudflare"]);

    expect(validateImages([PNG_DATA_URL, "https://example.com/photo.png"], cloudflare, ["images"])).toEqual([]);

    const badUrl = validateImages(["ftp://example.com/photo.png"], cloudflare, ["images"]);
    expect(badUrl).toHaveLength(1);
    expect(badUrl[0].path).toBe("images.0");

    const badType = validateImages([GIF_DATA_URL], cloudflare, ["images"]);
    expect(badType).toHaveLength(1);
    expect(badType[0].message).toContain("image/gif");

    const tooMany = validateImages([PNG_DATA_URL, PNG_DATA_URL, PNG_DATA_URL, PNG_DATA_URL, PNG_DATA_URL], cloudflare, [
      "images",
    ]);
    expect(tooMany.some((issue) => issue.message.includes("At most 4"))).toBe(true);

    const oversized = validateImages([PNG_DATA_URL], { maxImageBytes: 10 }, ["images"]);
    expect(oversized).toHaveLength(1);
    expect(oversized[0].message).toContain("per-image limit");

    const totalOversized = validateImages([PNG_DATA_URL, PNG_DATA_URL], { maxTotalImageBytes: 100 }, ["images"]);
    expect(totalOversized).toHaveLength(1);
    expect(totalOversized[0].message).toContain("Total image size");
  });

  it("validates audio and video clip counts, formats, and model support", () => {
    expect(validateAudioClips([AUDIO_DATA_URL], true)).toEqual([]);
    expect(validateAudioClips(Array(MAX_AUDIO_CLIPS + 1).fill(AUDIO_DATA_URL), true)).toHaveLength(1);
    expect(validateAudioClips(["https://example.com/a.wav"], true)).toHaveLength(1);
    expect(validateAudioClips([AUDIO_DATA_URL], false)[0].message).toContain("does not support audio");

    expect(validateVideoClips([VIDEO_DATA_URL], true)).toEqual([]);
    expect(validateVideoClips(Array(MAX_VIDEO_CLIPS + 1).fill(VIDEO_DATA_URL), true)).toHaveLength(1);
    expect(validateVideoClips(["https://example.com/v.mp4"], true)).toHaveLength(1);
    expect(validateVideoClips([VIDEO_DATA_URL], false)[0].message).toContain("does not support video");
  });
});
