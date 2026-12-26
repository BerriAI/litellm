import type { TFunction } from "i18next";
import i18n from "@/i18n/i18n";
import { issueLabel } from "./issueLabel";
import type { MediaItem } from "./schemas";
import type { SystemOnePayloadIssue } from "./validatePayload";

const MIB = 1024 * 1024;

export const MAX_AUDIO_CLIPS = 4;
export const MAX_VIDEO_CLIPS = 2;

export const IMAGE_URL_PATTERN =
  /^(?:data:image\/[^;,\s]+(?:;[^;,\s]+)*;base64,[A-Za-z0-9+/_-]+={0,2}|https?:\/\/\S+)$/i;
export const AUDIO_DATA_URL_PATTERN = /^data:audio\/[^;,\s]+;base64,.+$/i;
export const VIDEO_DATA_URL_PATTERN = /^data:video\/[^;,\s]+;base64,.+$/i;

export interface ImageLimits {
  maxImages?: number;
  maxImageBytes?: number;
  maxTotalImageBytes?: number;
  imageMediaTypes?: readonly string[];
}

const PROVIDER_IMAGE_LIMITS: Record<string, ImageLimits> = {
  cloudflare: {
    maxImages: 4,
    maxImageBytes: 4 * MIB,
    maxTotalImageBytes: 8 * MIB,
    imageMediaTypes: ["image/png", "image/jpeg", "image/jpg", "image/webp"],
  },
  gemini: {
    maxImages: 16,
    maxTotalImageBytes: 20 * MIB,
  },
  nace: {
    maxImages: 8,
    imageMediaTypes: ["image/png", "image/jpeg", "image/jpg", "image/webp"],
  },
  typesafe: {
    imageMediaTypes: ["image/png", "image/jpeg", "image/jpg"],
  },
};

function minDefined(a: number | undefined, b: number | undefined): number | undefined {
  if (a === undefined) return b;
  if (b === undefined) return a;
  return Math.min(a, b);
}

function intersectTypes(
  a: readonly string[] | undefined,
  b: readonly string[] | undefined,
): readonly string[] | undefined {
  if (a === undefined) return b;
  if (b === undefined) return a;
  return a.filter((type) => b.includes(type));
}

export function resolveImageLimits(providers?: readonly string[]): ImageLimits {
  if (!providers || providers.length === 0) {
    return {};
  }
  return providers.reduce<ImageLimits>((acc, provider) => {
    const next = PROVIDER_IMAGE_LIMITS[provider.toLowerCase()];
    if (!next) {
      return acc;
    }
    return {
      maxImages: minDefined(acc.maxImages, next.maxImages),
      maxImageBytes: minDefined(acc.maxImageBytes, next.maxImageBytes),
      maxTotalImageBytes: minDefined(acc.maxTotalImageBytes, next.maxTotalImageBytes),
      imageMediaTypes: intersectTypes(acc.imageMediaTypes, next.imageMediaTypes),
    };
  }, {});
}

export function imageMediaType(url: string): string | undefined {
  if (!url.toLowerCase().startsWith("data:")) {
    return undefined;
  }
  const comma = url.indexOf(",");
  if (comma === -1) {
    return undefined;
  }
  const header = url.slice(5, comma);
  const media = header.split(";")[0]?.trim().toLowerCase();
  return media || undefined;
}

export function decodedDataUrlBytes(url: string): number {
  if (!url.toLowerCase().startsWith("data:")) {
    return 0;
  }
  const comma = url.indexOf(",");
  if (comma === -1) {
    return 0;
  }
  const payload = url
    .slice(comma + 1)
    .replace(/\s+/g, "")
    .replace(/=+$/, "");
  return Math.floor((payload.length * 3) / 4);
}

export function formatBytes(bytes: number): string {
  if (bytes >= MIB) {
    const mib = bytes / MIB;
    return `${Number.isInteger(mib) ? mib : mib.toFixed(1)} MiB`;
  }
  if (bytes >= 1024) {
    return `${Math.round(bytes / 1024)} KiB`;
  }
  return `${bytes} B`;
}

export function isValidImageUrl(url: string): boolean {
  return IMAGE_URL_PATTERN.test(url.trim());
}

export function readFileAsDataUrl(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => {
      if (typeof reader.result === "string") {
        resolve(reader.result);
      } else {
        reject(new Error(`Failed to read ${file.name}`));
      }
    };
    reader.onerror = () => reject(reader.error ?? new Error(`Failed to read ${file.name}`));
    reader.readAsDataURL(file);
  });
}

const makeIssue = (path: readonly PropertyKey[], message: string, t: TFunction): SystemOnePayloadIssue => ({
  path: path.join("."),
  label: issueLabel(path, t),
  message,
  severity: "error",
});

const mediaItemToDataUrl = (item: MediaItem): string =>
  typeof item === "string" ? item : `data:${item.content_type};base64,${item.base64}`;

export function validateImages(
  images: readonly MediaItem[],
  limits: ImageLimits,
  path: readonly PropertyKey[],
  t: TFunction = i18n.t.bind(i18n),
): SystemOnePayloadIssue[] {
  const issues: SystemOnePayloadIssue[] = [];

  if (limits.maxImages !== undefined && images.length > limits.maxImages) {
    issues.push(
      makeIssue(
        path,
        t("playground.systemOne.media.tooManyImages", { max: limits.maxImages, count: images.length }),
        t,
      ),
    );
  }

  let totalBytes = 0;
  images.forEach((item, index) => {
    const url = mediaItemToDataUrl(item);
    const itemPath = [...path, index];
    if (!IMAGE_URL_PATTERN.test(url)) {
      issues.push(makeIssue(itemPath, t("playground.systemOne.media.invalidImageUrl"), t));
      return;
    }
    const media = imageMediaType(url);
    if (media && limits.imageMediaTypes && !limits.imageMediaTypes.includes(media)) {
      issues.push(
        makeIssue(
          itemPath,
          t("playground.systemOne.media.unsupportedImageType", {
            type: media,
            allowed: limits.imageMediaTypes.join(", "),
          }),
          t,
        ),
      );
    }
    const size = decodedDataUrlBytes(url);
    totalBytes += size;
    if (limits.maxImageBytes !== undefined && size > limits.maxImageBytes) {
      issues.push(
        makeIssue(
          itemPath,
          t("playground.systemOne.media.imageTooLarge", {
            size: formatBytes(size),
            max: formatBytes(limits.maxImageBytes),
          }),
          t,
        ),
      );
    }
  });

  if (limits.maxTotalImageBytes !== undefined && totalBytes > limits.maxTotalImageBytes) {
    issues.push(
      makeIssue(
        path,
        t("playground.systemOne.media.totalImagesTooLarge", {
          size: formatBytes(totalBytes),
          max: formatBytes(limits.maxTotalImageBytes),
        }),
        t,
      ),
    );
  }

  return issues;
}

export function validateAudioClips(
  audio: readonly MediaItem[],
  supportsAudio: boolean | undefined,
  t: TFunction = i18n.t.bind(i18n),
): SystemOnePayloadIssue[] {
  const issues: SystemOnePayloadIssue[] = [];
  if (audio.length === 0) {
    return issues;
  }
  if (supportsAudio === false) {
    issues.push(makeIssue(["audio"], t("playground.systemOne.media.audioNotSupported"), t));
  }
  if (audio.length > MAX_AUDIO_CLIPS) {
    issues.push(
      makeIssue(
        ["audio"],
        t("playground.systemOne.media.tooManyAudio", { max: MAX_AUDIO_CLIPS, count: audio.length }),
        t,
      ),
    );
  }
  audio.forEach((clip, index) => {
    if (!AUDIO_DATA_URL_PATTERN.test(mediaItemToDataUrl(clip))) {
      issues.push(makeIssue(["audio", index], t("playground.systemOne.media.invalidAudioClip"), t));
    }
  });
  return issues;
}

export function validateVideoClips(
  videos: readonly MediaItem[],
  supportsVideo: boolean | undefined,
  t: TFunction = i18n.t.bind(i18n),
): SystemOnePayloadIssue[] {
  const issues: SystemOnePayloadIssue[] = [];
  if (videos.length === 0) {
    return issues;
  }
  if (supportsVideo === false) {
    issues.push(makeIssue(["videos"], t("playground.systemOne.media.videoNotSupported"), t));
  }
  if (videos.length > MAX_VIDEO_CLIPS) {
    issues.push(
      makeIssue(
        ["videos"],
        t("playground.systemOne.media.tooManyVideos", { max: MAX_VIDEO_CLIPS, count: videos.length }),
        t,
      ),
    );
  }
  videos.forEach((clip, index) => {
    if (!VIDEO_DATA_URL_PATTERN.test(mediaItemToDataUrl(clip))) {
      issues.push(makeIssue(["videos", index], t("playground.systemOne.media.invalidVideoClip"), t));
    }
  });
  return issues;
}
