"use client";

import { useQuery } from "@tanstack/react-query";
import { ArrowUpRight, Layers2 } from "lucide-react";
import { type ComponentType, useEffect, useMemo, useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import Markdown from "react-markdown";
import remarkGfm from "remark-gfm";

import { openArtifact, type Artifact, type OpenedArtifact } from "../api";
import { artifactFrameDocument, artifactViewerHref } from "../utils";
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

const previewCacheTime = 30_000;

function ArtifactPreview({ artifact, scope, width }: { artifact: Artifact; scope: string; width: number }) {
  const { t } = useTranslation();
  const query = {
    queryKey: ["artifactPreview", scope, artifact.artifact_id, artifact.updated_at],
    queryFn: () => openArtifact(artifact.artifact_id, true),
    retry: false,
    staleTime: previewCacheTime,
    gcTime: previewCacheTime,
  };
  const preview = useQuery(query);
  const page = preview.data;
  if (!page?.in_explore)
    return (
      <div className={styles.placeholder}>
        <Layers2 size={28} />
        {preview.isError && <span>{t("artifacts.browse.previewUnavailable")}</span>}
      </div>
    );
  const Preview = previews[page.source.format];
  return <Preview content={page.source.content} title={artifact.title} width={width} />;
}

function ArtifactCard({ artifact, scope, lead }: { artifact: Artifact; scope: string; lead: boolean }) {
  const { t } = useTranslation();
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

  const owner = artifact.owner_user_email || artifact.owner_user_id;
  return (
    <a
      href={artifactViewerHref(artifact.artifact_id)}
      className={lead ? styles.lead : styles.card}
      aria-label={artifact.title}
    >
      <div className={styles.cover} ref={cover} aria-hidden="true" inert>
        {visible && <ArtifactPreview artifact={artifact} scope={scope} width={width} />}
      </div>
      <div className={styles.caption}>
        <div>
          <h2>{artifact.title}</h2>
          <p>{owner}</p>
        </div>
        {lead && (
          <span className={styles.open}>
            {t("artifacts.browse.open")}
            <ArrowUpRight size={15} aria-hidden="true" />
          </span>
        )}
      </div>
    </a>
  );
}

export function ExploreGallery({
  artifacts,
  scope,
  loading,
  hasMore,
  searching,
}: {
  artifacts: Artifact[];
  scope: string;
  loading: boolean;
  hasMore: boolean;
  searching: boolean;
}) {
  const { t } = useTranslation();
  if (loading)
    return (
      <div className={styles.grid} aria-busy="true">
        {[0, 1, 2].map((i) => (
          <div key={i} className={styles.cover} />
        ))}
      </div>
    );
  if (!artifacts.length)
    return hasMore ? null : (
      <div role="status" className={styles.empty}>
        <Layers2 size={28} />
        <h2>{t(searching ? "artifacts.browse.noMatches" : "artifacts.browse.empty")}</h2>
        {!searching && <p>{t("artifacts.browse.emptyHint")}</p>}
      </div>
    );
  return (
    <div className={styles.grid}>
      {artifacts.map((artifact, index) => (
        <ArtifactCard key={artifact.artifact_id} artifact={artifact} scope={scope} lead={index === 0 && !searching} />
      ))}
    </div>
  );
}
