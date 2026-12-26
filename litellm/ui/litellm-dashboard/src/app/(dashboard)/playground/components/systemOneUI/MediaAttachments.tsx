"use client";

import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { ImagePlus, Link2, Music, Video, X } from "lucide-react";
import { useEffect, useId, useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import {
  decodedDataUrlBytes,
  formatBytes,
  imageMediaType,
  isValidImageUrl,
  readFileAsDataUrl,
  type ImageLimits,
} from "./lib/mediaValidation";

interface ImageAttachmentsProps {
  images: readonly string[];
  limits: ImageLimits;
  onChange: (updater: (current: readonly string[]) => string[]) => void;
}

function summarizeLimits(limits: ImageLimits): string | undefined {
  const parts: string[] = [];
  if (limits.maxImages !== undefined) {
    parts.push(`max ${limits.maxImages}`);
  }
  if (limits.maxImageBytes !== undefined) {
    parts.push(`${formatBytes(limits.maxImageBytes)} each`);
  }
  if (limits.maxTotalImageBytes !== undefined) {
    parts.push(`${formatBytes(limits.maxTotalImageBytes)} total`);
  }
  if (limits.imageMediaTypes && limits.imageMediaTypes.length > 0) {
    const names = Array.from(
      new Set(
        limits.imageMediaTypes.map((type) =>
          type
            .replace(/^image\//, "")
            .toUpperCase()
            .replace("JPG", "JPEG"),
        ),
      ),
    );
    parts.push(names.join(", "));
  }
  return parts.length > 0 ? parts.join(" · ") : undefined;
}

function imageCaption(url: string): string {
  if (url.startsWith("data:")) {
    const media =
      imageMediaType(url)
        ?.replace(/^image\//, "")
        .toUpperCase() ?? "IMAGE";
    return `${media} · ${formatBytes(decodedDataUrlBytes(url))}`;
  }
  try {
    const parsed = new URL(url);
    const segment = parsed.pathname.split("/").filter(Boolean).pop();
    return segment || parsed.hostname;
  } catch {
    return url;
  }
}

function appendImagesWithinLimits(current: readonly string[], added: readonly string[], limits: ImageLimits): string[] {
  const next = [...current];
  let totalBytes = current.reduce((sum, url) => sum + decodedDataUrlBytes(url), 0);
  for (const dataUrl of added) {
    if (limits.maxImages !== undefined && next.length >= limits.maxImages) {
      break;
    }
    const bytes = decodedDataUrlBytes(dataUrl);
    if (limits.maxTotalImageBytes !== undefined && totalBytes + bytes > limits.maxTotalImageBytes) {
      continue;
    }
    totalBytes += bytes;
    next.push(dataUrl);
  }
  return next;
}

export function ImageAttachments({ images, limits, onChange }: ImageAttachmentsProps) {
  const { t } = useTranslation();
  const fileInputId = useId();
  const urlInputId = useId();
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const mountedRef = useRef(true);
  const [urlDraft, setUrlDraft] = useState("");
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);

  const accept = limits.imageMediaTypes?.length ? limits.imageMediaTypes.join(",") : "image/*";
  const atLimit = limits.maxImages !== undefined && images.length >= limits.maxImages;
  const limitSummary = summarizeLimits(limits);

  async function handleFiles(fileList: FileList | null) {
    if (!fileList || fileList.length === 0) {
      return;
    }
    setError(null);
    const files = Array.from(fileList);
    const added: string[] = [];
    let count = images.length;
    let totalBytes = images.reduce((sum, url) => sum + decodedDataUrlBytes(url), 0);

    for (const file of files) {
      if (limits.maxImages !== undefined && count >= limits.maxImages) {
        setError(t("playground.systemOne.media.tooManyImages", { max: limits.maxImages, count: count + 1 }));
        break;
      }
      const type = file.type.toLowerCase();
      if (!type.startsWith("image/")) {
        setError(t("playground.systemOne.media.invalidImageFile", { name: file.name }));
        continue;
      }
      if (limits.imageMediaTypes && !limits.imageMediaTypes.includes(type)) {
        setError(
          t("playground.systemOne.media.unsupportedImageType", {
            type,
            allowed: limits.imageMediaTypes.join(", "),
          }),
        );
        continue;
      }
      if (limits.maxImageBytes !== undefined && file.size > limits.maxImageBytes) {
        setError(
          t("playground.systemOne.media.imageTooLarge", {
            size: formatBytes(file.size),
            max: formatBytes(limits.maxImageBytes),
          }),
        );
        continue;
      }
      if (limits.maxTotalImageBytes !== undefined && totalBytes + file.size > limits.maxTotalImageBytes) {
        setError(
          t("playground.systemOne.media.totalImagesTooLarge", {
            size: formatBytes(totalBytes + file.size),
            max: formatBytes(limits.maxTotalImageBytes),
          }),
        );
        continue;
      }
      try {
        const dataUrl = await readFileAsDataUrl(file);
        if (!mountedRef.current) {
          return;
        }
        totalBytes += decodedDataUrlBytes(dataUrl);
        count += 1;
        added.push(dataUrl);
      } catch {
        if (!mountedRef.current) {
          return;
        }
        setError(t("playground.systemOne.media.fileReadError", { name: file.name }));
      }
    }

    if (added.length > 0) {
      onChange((current) => appendImagesWithinLimits(current, added, limits));
    }
    if (fileInputRef.current) {
      fileInputRef.current.value = "";
    }
  }

  function handleAddUrl() {
    const trimmed = urlDraft.trim();
    if (!trimmed) {
      return;
    }
    if (limits.maxImages !== undefined && images.length >= limits.maxImages) {
      setError(t("playground.systemOne.media.tooManyImages", { max: limits.maxImages, count: images.length + 1 }));
      return;
    }
    if (!isValidImageUrl(trimmed)) {
      setError(t("playground.systemOne.media.invalidImageUrl"));
      return;
    }
    const media = imageMediaType(trimmed);
    if (media && limits.imageMediaTypes && !limits.imageMediaTypes.includes(media)) {
      setError(
        t("playground.systemOne.media.unsupportedImageType", {
          type: media,
          allowed: limits.imageMediaTypes.join(", "),
        }),
      );
      return;
    }
    const bytes = decodedDataUrlBytes(trimmed);
    if (limits.maxImageBytes !== undefined && bytes > limits.maxImageBytes) {
      setError(
        t("playground.systemOne.media.imageTooLarge", {
          size: formatBytes(bytes),
          max: formatBytes(limits.maxImageBytes),
        }),
      );
      return;
    }
    const totalBytes = images.reduce((sum, url) => sum + decodedDataUrlBytes(url), 0);
    if (limits.maxTotalImageBytes !== undefined && totalBytes + bytes > limits.maxTotalImageBytes) {
      setError(
        t("playground.systemOne.media.totalImagesTooLarge", {
          size: formatBytes(totalBytes + bytes),
          max: formatBytes(limits.maxTotalImageBytes),
        }),
      );
      return;
    }
    setError(null);
    setUrlDraft("");
    onChange((current) => appendImagesWithinLimits(current, [trimmed], limits));
  }

  return (
    <div className="grid gap-2 rounded-md border bg-muted/20 p-2.5">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <span className="text-xs font-medium">{t("playground.systemOne.media.images")}</span>
          {limitSummary && <span className="text-xs text-muted-foreground">{limitSummary}</span>}
        </div>
        <div>
          <input
            ref={fileInputRef}
            id={fileInputId}
            type="file"
            accept={accept}
            multiple
            className="sr-only"
            aria-label={t("playground.systemOne.media.uploadImages")}
            onChange={(event) => {
              void handleFiles(event.target.files);
            }}
          />
          <Button
            type="button"
            variant="outline"
            size="sm"
            disabled={atLimit}
            onClick={() => fileInputRef.current?.click()}
          >
            <ImagePlus className="h-3.5 w-3.5" />
            {t("playground.systemOne.media.uploadImages")}
          </Button>
        </div>
      </div>

      <div className="flex items-center gap-2">
        <Input
          id={urlInputId}
          value={urlDraft}
          disabled={atLimit}
          aria-label={t("playground.systemOne.media.imageUrlInput")}
          placeholder={t("playground.systemOne.media.imageUrlPlaceholder")}
          onChange={(event) => {
            setUrlDraft(event.target.value);
            if (error) setError(null);
          }}
          onKeyDown={(event) => {
            if (event.key === "Enter") {
              event.preventDefault();
              handleAddUrl();
            }
          }}
        />
        <Button type="button" variant="outline" size="sm" disabled={atLimit || !urlDraft.trim()} onClick={handleAddUrl}>
          <Link2 className="h-3.5 w-3.5" />
          {t("playground.systemOne.media.addUrl")}
        </Button>
      </div>

      {error && (
        <p role="alert" className="text-xs text-destructive">
          {error}
        </p>
      )}

      {images.length > 0 && (
        <div className="flex flex-wrap gap-2">
          {images.map((url, index) => (
            <div
              key={`${index}-${url.slice(0, 32)}`}
              className="group relative flex w-24 flex-col overflow-hidden rounded-md border bg-background"
            >
              <img
                src={url}
                alt={t("playground.systemOne.media.imageThumbnailAlt", { number: index + 1 })}
                className="h-16 w-full object-cover"
              />
              <span className="truncate px-1.5 py-1 text-[10px] text-muted-foreground" title={url}>
                {imageCaption(url)}
              </span>
              <button
                type="button"
                aria-label={t("playground.systemOne.media.removeImage", { number: index + 1 })}
                onClick={() => onChange((current) => current.filter((_, i) => i !== index))}
                className="absolute right-1 top-1 flex h-5 w-5 items-center justify-center rounded-full bg-background/90 text-foreground shadow-sm hover:bg-destructive hover:text-destructive-foreground"
              >
                <X className="h-3 w-3" />
              </button>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

interface ClipAttachmentsProps {
  kind: "audio" | "video";
  clips: readonly string[];
  maxClips: number;
  onChange: (updater: (current: readonly string[]) => string[]) => void;
}

export function ClipAttachments({ kind, clips, maxClips, onChange }: ClipAttachmentsProps) {
  const { t } = useTranslation();
  const fileInputId = useId();
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const mountedRef = useRef(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);

  const isAudio = kind === "audio";
  const atLimit = clips.length >= maxClips;
  const Icon = isAudio ? Music : Video;

  async function handleFiles(fileList: FileList | null) {
    if (!fileList || fileList.length === 0) {
      return;
    }
    setError(null);
    const files = Array.from(fileList);
    const added: string[] = [];
    let count = clips.length;

    for (const file of files) {
      if (count >= maxClips) {
        setError(
          isAudio
            ? t("playground.systemOne.media.tooManyAudio", { max: maxClips, count: count + 1 })
            : t("playground.systemOne.media.tooManyVideos", { max: maxClips, count: count + 1 }),
        );
        break;
      }
      if (!file.type.toLowerCase().startsWith(`${kind}/`)) {
        setError(
          isAudio
            ? t("playground.systemOne.media.invalidAudioFile", { name: file.name })
            : t("playground.systemOne.media.invalidVideoFile", { name: file.name }),
        );
        continue;
      }
      try {
        const dataUrl = await readFileAsDataUrl(file);
        if (!mountedRef.current) {
          return;
        }
        count += 1;
        added.push(dataUrl);
      } catch {
        if (!mountedRef.current) {
          return;
        }
        setError(t("playground.systemOne.media.fileReadError", { name: file.name }));
      }
    }

    if (added.length > 0) {
      onChange((current) => [...current, ...added].slice(0, maxClips));
    }
    if (fileInputRef.current) {
      fileInputRef.current.value = "";
    }
  }

  return (
    <div className="grid gap-2 rounded-md border bg-muted/20 p-2.5">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <span className="text-xs font-medium">
            {isAudio ? t("playground.systemOne.media.audio") : t("playground.systemOne.media.videos")}
          </span>
          <span className="text-xs text-muted-foreground tabular-nums">
            {clips.length} / {maxClips}
          </span>
        </div>
        <div>
          <input
            ref={fileInputRef}
            id={fileInputId}
            type="file"
            accept={`${kind}/*`}
            multiple
            className="sr-only"
            aria-label={
              isAudio ? t("playground.systemOne.media.uploadAudio") : t("playground.systemOne.media.uploadVideos")
            }
            onChange={(event) => {
              void handleFiles(event.target.files);
            }}
          />
          <Button
            type="button"
            variant="outline"
            size="sm"
            disabled={atLimit}
            onClick={() => fileInputRef.current?.click()}
          >
            <Icon className="h-3.5 w-3.5" />
            {isAudio ? t("playground.systemOne.media.uploadAudio") : t("playground.systemOne.media.uploadVideos")}
          </Button>
        </div>
      </div>

      {error && (
        <p role="alert" className="text-xs text-destructive">
          {error}
        </p>
      )}

      {clips.length > 0 && (
        <div className="grid gap-2">
          {clips.map((clip, index) => (
            <div
              key={`${index}-${clip.slice(0, 32)}`}
              className="flex items-center justify-between gap-2 rounded-md border bg-background px-2.5 py-1.5"
            >
              <div className="flex min-w-0 flex-1 items-center gap-2">
                {isAudio ? (
                  <audio controls src={clip} className="h-8 max-w-full flex-1" />
                ) : (
                  <video controls src={clip} className="max-h-24 rounded" />
                )}
                <span className="shrink-0 text-xs text-muted-foreground tabular-nums">
                  {formatBytes(decodedDataUrlBytes(clip))}
                </span>
              </div>
              <button
                type="button"
                aria-label={
                  isAudio
                    ? t("playground.systemOne.media.removeAudio", { number: index + 1 })
                    : t("playground.systemOne.media.removeVideo", { number: index + 1 })
                }
                onClick={() => onChange((current) => current.filter((_, i) => i !== index))}
                className="flex h-6 w-6 shrink-0 items-center justify-center rounded-md text-muted-foreground hover:bg-destructive/10 hover:text-destructive"
              >
                <X className="h-3.5 w-3.5" />
              </button>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
