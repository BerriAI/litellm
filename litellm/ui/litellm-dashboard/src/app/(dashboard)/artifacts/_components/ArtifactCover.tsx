"use client";

import { useQuery } from "@tanstack/react-query";
import { Layers2 } from "lucide-react";
import { type ComponentType, useEffect, useMemo, useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import Markdown from "react-markdown";
import remarkGfm from "remark-gfm";

import { openArtifact, type Artifact, type OpenedArtifact } from "../api";
import { artifactFrameDocument } from "../utils";
import styles from "./explore.module.css";

const documentElements = [
  "h1",
  "h2",
  "h3",
  "h4",
  "p",
  "strong",
  "em",
  "ul",
  "ol",
  "li",
  "blockquote",
  "pre",
  "code",
  "table",
  "thead",
  "tbody",
  "tr",
  "td",
  "th",
  "hr",
];

function staticDocument(html: string) {
  const template = document.createElement("template");
  template.innerHTML = html;
  template.content.querySelectorAll("script, style, title, template, noscript").forEach((node) => node.remove());
  if (
    !template.content.textContent?.trim() &&
    !template.content.querySelector("svg, img, video[poster], input, table, [style]")
  )
    return null;
  return artifactFrameDocument(html);
}

interface PreviewProps {
  content: string;
  title: string;
  width: number;
}

function HtmlPreview({ content, title, width }: PreviewProps) {
  const document = useMemo(() => staticDocument(content), [content]);
  if (!document) return <div className={styles.typeCover}>{title}</div>;
  return (
    <iframe
      title={title}
      sandbox=""
      referrerPolicy="no-referrer"
      tabIndex={-1}
      srcDoc={document}
      className={styles.app}
      style={{ transform: `scale(${width / 960})` }}
    />
  );
}

function MarkdownPreview({ content }: PreviewProps) {
  return (
    <div className={styles.paper}>
      <article className={styles.sheet}>
        <Markdown remarkPlugins={[remarkGfm]} allowedElements={documentElements} unwrapDisallowed skipHtml>
          {content.slice(0, 2400)}
        </Markdown>
      </article>
    </div>
  );
}

const previews: Record<OpenedArtifact["source"]["format"], ComponentType<PreviewProps>> = {
  html: HtmlPreview,
  markdown: MarkdownPreview,
};

export const ARTIFACT_PREVIEW_KEY = "artifactPreview";
const previewCacheTime = 30_000;

type CoverProps = {
  artifact: Artifact;
  scope: string;
  collection: "library" | "explore";
};

function ArtifactPreview({ artifact, scope, collection, width }: CoverProps & { width: number }) {
  const { t } = useTranslation();
  const query = {
    queryKey: [ARTIFACT_PREVIEW_KEY, scope, artifact.artifact_id, artifact.updated_at],
    queryFn: () => openArtifact(artifact.artifact_id, true),
    retry: false,
    staleTime: previewCacheTime,
    gcTime: previewCacheTime,
  };
  const preview = useQuery(query);
  const page = preview.data;
  if (!page || (collection === "explore" && !page.in_explore))
    return (
      <div className={styles.placeholder}>
        <Layers2 size={28} />
        {preview.isError && <span>{t("artifacts.browse.previewUnavailable")}</span>}
      </div>
    );
  const Preview = previews[page.source.format];
  return <Preview content={page.source.content} title={artifact.title} width={width} />;
}

export function ArtifactCover({ className, ...props }: CoverProps & { className?: string }) {
  const cover = useRef<HTMLDivElement>(null);
  const [visible, setVisible] = useState(false);
  const [width, setWidth] = useState(0);

  useEffect(() => {
    const element = cover.current;
    if (!element) return;
    const size = new ResizeObserver(([entry]) => setWidth(entry.contentRect.width));
    const viewport = new IntersectionObserver(([entry]) => setVisible(entry.isIntersecting));
    size.observe(element);
    viewport.observe(element);
    return () => {
      size.disconnect();
      viewport.disconnect();
    };
  }, []);

  return (
    <div className={className ?? styles.cover} ref={cover} aria-hidden="true" inert>
      {visible && <ArtifactPreview {...props} width={width} />}
    </div>
  );
}
