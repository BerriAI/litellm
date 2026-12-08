import { uiHref } from "@/utils/uiHref";

import type { ArtifactVisibility } from "./api";

export const ARTIFACT_VISIBILITIES = [
  "private",
  "team",
  "everyone",
  "public",
] as const satisfies readonly ArtifactVisibility[];

/** The page that shows one artifact on its own, which is also the link people share. */
export const artifactViewerHref = (artifactId: string): string =>
  `${uiHref("artifact")}?id=${encodeURIComponent(artifactId)}`;

interface SharingAllowed {
  publicLinks: boolean;
  everyone: boolean;
  team: boolean;
}

export const selectableVisibilities = (allowed: SharingAllowed, current: ArtifactVisibility): ArtifactVisibility[] => {
  const offered: Record<ArtifactVisibility, boolean> = {
    private: true,
    team: allowed.team,
    everyone: allowed.everyone,
    public: allowed.publicLinks,
  };
  return ARTIFACT_VISIBILITIES.filter((visibility) => visibility === current || offered[visibility]);
};

const FRAME_POLICY = [
  "default-src 'none'",
  "script-src 'unsafe-inline'",
  "style-src 'unsafe-inline'",
  "img-src data: blob:",
  "font-src data:",
  "media-src data: blob:",
  "base-uri 'none'",
  "form-action 'none'",
  "frame-src 'none'",
].join("; ");

const asAttribute = (value: string): string =>
  value.replaceAll("&", "&amp;").replaceAll('"', "&quot;").replaceAll("<", "&lt;").replaceAll(">", "&gt;");

/**
 * The document for the outer of two sandboxed frames an artifact is shown in. It is written here, holds no script,
 * and carries the content policy, which the artifact's own frame inherits and cannot remove. The outer frame is
 * what stops the artifact from navigating its frame to another site, since a frame's navigations are checked
 * against its parent's policy.
 */
export const artifactFrameDocument = (html: string): string =>
  `<!doctype html><html><head><meta charset="utf-8">` +
  `<meta http-equiv="Content-Security-Policy" content="${FRAME_POLICY}">` +
  `<style>html,body{height:100%;margin:0}iframe{display:block;width:100%;height:100%;border:0}</style></head>` +
  `<body><iframe sandbox="allow-scripts" referrerpolicy="no-referrer" srcdoc="${asAttribute(html)}"></iframe></body></html>`;
