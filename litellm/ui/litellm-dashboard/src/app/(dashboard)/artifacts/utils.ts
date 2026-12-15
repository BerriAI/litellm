import type { TFunction } from "i18next";
import { uiHref } from "@/utils/uiHref";

import type { Artifact, ArtifactDomains, ArtifactVisibility } from "./api";
import { dataOrigin, isDomain } from "./domains";

export const ARTIFACT_VISIBILITIES = [
  "private",
  "team",
  "org",
  "everyone",
  "public",
] as const satisfies readonly ArtifactVisibility[];

type ArtifactAudience = NonNullable<Artifact["max_audience"]>;

const AUDIENCES = ["none", "users", "team", "org", "everyone", "public"] as const satisfies readonly ArtifactAudience[];

const AUDIENCE_NEEDED: Record<ArtifactVisibility, ArtifactAudience> = {
  private: "none",
  team: "team",
  org: "org",
  everyone: "everyone",
  public: "public",
};

export const artifactViewerHref = (artifactId: string): string =>
  `${uiHref("artifact")}?id=${encodeURIComponent(artifactId)}`;

interface SharingAllowed {
  publicLinks: boolean;
  everyone: boolean;
  team: boolean;
  org?: boolean;
  /** The widest audience an admin's limit allows this artifact. Absent or null when no limit is set. */
  maxAudience?: ArtifactAudience | null;
}

export const selectableVisibilities = (allowed: SharingAllowed, current: ArtifactVisibility): ArtifactVisibility[] => {
  const offered: Record<ArtifactVisibility, boolean> = {
    private: true,
    team: allowed.team,
    org: allowed.org ?? false,
    everyone: allowed.everyone,
    public: allowed.publicLinks,
  };
  const withinLimit = (visibility: ArtifactVisibility): boolean =>
    allowed.maxAudience == null ||
    AUDIENCES.indexOf(AUDIENCE_NEEDED[visibility]) <= AUDIENCES.indexOf(allowed.maxAudience);
  return ARTIFACT_VISIBILITIES.filter(
    (visibility) => visibility === current || (offered[visibility] && withinLimit(visibility)),
  );
};

/** Whether new people can be invited. A limit of none still lets the people already invited be removed. */
export const allowsNewInvites = (maxAudience?: ArtifactAudience | null): boolean => maxAudience !== "none";

const framePolicy = (images: string[], data: string[]) => {
  const origins = data.map(dataOrigin).filter(Boolean);
  return [
    "default-src 'none'",
    "script-src 'unsafe-inline'",
    "style-src 'unsafe-inline'",
    ["img-src data: blob:", ...images.filter(isDomain).map((domain) => `https://${domain}`)].join(" "),
    ...(origins.length ? [`connect-src ${origins.join(" ")}`] : []),
    "font-src data:",
    "media-src data: blob:",
    "base-uri 'none'",
    "form-action 'none'",
    "frame-src 'none'",
  ].join("; ");
};

const asAttribute = (value: string): string =>
  value.replaceAll("&", "&amp;").replaceAll('"', "&quot;").replaceAll("<", "&lt;").replaceAll(">", "&gt;");

/**
 * The document for the outer of two sandboxed frames an artifact is shown in. It is written here, holds no script,
 * and carries the content policy, which the artifact's own frame inherits and cannot remove. The outer frame is
 * what stops the artifact from navigating its frame to another site, since a frame's navigations are checked
 * against its parent's policy.
 */
export const artifactFrameDocument = (html: string, policy?: ArtifactDomains | null): string =>
  frame(
    withFrameLinks(html, Boolean(policy?.allowed_link_domains.length)),
    policy?.allowed_image_domains ?? [],
    policy?.allowed_data_origins ?? [],
  );

const withFrameLinks = (html: string, allowExternalLinks: boolean) => {
  const externalLinkListener = allowExternalLinks
    ? `
  document.addEventListener("click", event => {
    const href = event.target.closest?.("a[href]")?.getAttribute("href");
    if (!href || /^\\s*(#|javascript:)/i.test(href)) return;
    event.preventDefault();
    if (event.isTrusted) parent.parent.postMessage({type:"artifact-link", href}, "*");
  }, true);`
    : "";
  return html.replace(
    /^(?:\s|<!--[\s\S]*?-->)*(?:<!doctype\s[^>]*>)?/i,
    `$&<script>
(() => {
  const decode = value => { try { return decodeURIComponent(value); } catch { return value; } };
  const findAnchor = id => Array.from(document.getElementsByName(id)).find(el => el.tagName === "A") || null;
  const focusTarget = target => {
    if (typeof target.focus !== "function") return;
    if (target.tabIndex < 0 && !target.hasAttribute("tabindex")) {
      target.setAttribute("tabindex", "-1");
      target.addEventListener("blur", () => target.removeAttribute("tabindex"), { once: true });
    }
    target.focus({ preventScroll: true });
  };
  window.addEventListener("click", event => {
    if (event.defaultPrevented) return;
    const href = event.target.closest?.("a[href]")?.getAttribute("href")?.trim();
    if (!href || !href.startsWith("#")) return;
    event.preventDefault();
    const id = decode(href.slice(1));
    const target = id ? document.getElementById(id) || findAnchor(id) : null;
    if (target) {
      target.scrollIntoView();
      focusTarget(target);
    } else if (!id || id.toLowerCase() === "top") {
      window.scrollTo(0, 0);
    }
  });${externalLinkListener}
})();
</script>`,
  );
};

export const markdownImageDocument = (url: URL, domains: string[]) =>
  frame(
    `<style>body{margin:0}img{width:100%;height:100%;object-fit:contain}</style><img src="${asAttribute(url.href)}" alt="">`,
    domains,
  );

const frame = (html: string, images: string[], data: string[] = []): string =>
  `<!doctype html><html><head><meta charset="utf-8">` +
  `<meta http-equiv="Content-Security-Policy" content="${asAttribute(framePolicy(images, data))}">` +
  `<style>html,body{height:100%;margin:0}iframe{display:block;width:100%;height:100%;border:0}</style></head>` +
  `<body><iframe sandbox="allow-scripts" referrerpolicy="no-referrer" srcdoc="${asAttribute(html)}"></iframe></body></html>`;

export function sharedLabel(share: NonNullable<Artifact["shared_via"]>, t: TFunction): string {
  switch (share.kind) {
    case "direct":
      return t("artifacts.browse.sharedDirect");
    case "team":
      return t("artifacts.browse.via", { team: share.team_alias ?? share.team_id });
  }
}
