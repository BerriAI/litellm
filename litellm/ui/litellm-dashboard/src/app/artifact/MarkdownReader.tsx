"use client";

import Image from "next/image";
import { Link2, MessageSquarePlus } from "lucide-react";
import { memo, useEffect, useState, type ReactNode, type RefObject } from "react";
import { useTranslation } from "react-i18next";
import Markdown, { type Components } from "react-markdown";
import remarkGfm from "remark-gfm";

import type { ArtifactDomains } from "@/app/(dashboard)/artifacts/api";
import { allowedDestination } from "@/app/(dashboard)/artifacts/domains";
import { markdownImageDocument } from "@/app/(dashboard)/artifacts/utils";
import { Button } from "@/components/ui/button";
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover";
import { productNames } from "@/i18n/untranslated/productNames";
import { toast } from "@/lib/toast";
import { uiHref } from "@/utils/uiHref";
import { markdownSections } from "./markdownSections";
import { passageFragment, passageRange, revealSection } from "./passage";
import styles from "./reader.module.css";

const passageHighlight = "litellm-artifact-passage";

type Destinations = {
  policy: ArtifactDomains | null | undefined;
  requestLink: (href: string) => void;
};

const components = ({ policy, requestLink }: Destinations): Components => ({
  table: ({ children }) => (
    <div className={styles.tableScroll}>
      <table>{children}</table>
    </div>
  ),
  img: ({ src, alt }) => {
    const domains = policy?.allowed_image_domains;
    const url = typeof src === "string" && domains && allowedDestination(src, domains);
    if (!url || !domains) return <>{alt}</>;
    // Keep image redirects under the same CSP as HTML artifacts, outside the dashboard document.
    return (
      <iframe
        title={alt || url.hostname}
        sandbox=""
        referrerPolicy="no-referrer"
        tabIndex={-1}
        className="pointer-events-none aspect-video w-full border-0"
        loading="lazy"
        srcDoc={markdownImageDocument(url, domains)}
      />
    );
  },
  a: ({ node, href, children, ...props }) => {
    if (href && policy && allowedDestination(href, policy.allowed_link_domains)) {
      return (
        <button className="cursor-pointer text-primary underline" onClick={() => requestLink(href)}>
          {children}
        </button>
      );
    }
    if (!href?.startsWith("#")) return <>{children}</>;
    const isFootnote =
      node?.properties.dataFootnoteRef !== undefined || node?.properties.dataFootnoteBackref !== undefined;
    return (
      <a {...props} href={isFootnote ? href : `#section-${href.slice(1)}`}>
        {children}
      </a>
    );
  },
});

const Document = memo(function Document({ source, ...destinations }: { source: string } & Destinations) {
  return (
    <Markdown remarkPlugins={[remarkGfm]} rehypePlugins={[markdownSections]} components={components(destinations)}>
      {source}
    </Markdown>
  );
});

type Heading = { id: string; label: string; level: number };
type SelectionAction = { fragment: string; top: number; left: number };

export function MarkdownReader({
  source,
  fingerprint,
  title,
  notice,
  article,
  onComment,
  share,
  policy,
  requestLink,
}: Destinations & {
  source: string;
  fingerprint: string;
  title: string;
  notice: string;
  article: RefObject<HTMLElement | null>;
  onComment?: (fragment: string) => void;
  share?: ReactNode;
}) {
  const { t } = useTranslation();
  const [outline, setOutline] = useState<Heading[]>([]);
  const [outlineOpen, setOutlineOpen] = useState(false);
  const [active, setActive] = useState("");
  const [selection, setSelection] = useState<SelectionAction>();
  const [stale, setStale] = useState(false);

  useEffect(() => {
    const body = article.current;
    if (!body) return;
    const sections = Array.from(body.querySelectorAll<HTMLDetailsElement>("details[id]"));
    setOutline(
      sections.map(({ id, firstElementChild }) => ({
        id,
        label: firstElementChild?.textContent ?? "",
        level: Number(firstElementChild?.firstElementChild?.tagName.slice(1)),
      })),
    );

    function updateActive() {
      const current = sections.findLast(
        (section) => section.getClientRects().length && section.getBoundingClientRect().top <= 86,
      );
      setActive(current?.id ?? "");
    }
    function openTarget() {
      if (!body) return;
      setSelection(undefined);
      setStale(false);
      window.CSS?.highlights?.delete(passageHighlight);
      const hash = window.location.hash;
      const range = passageRange(body, hash, fingerprint);
      if (range === "stale") {
        setStale(true);
        return;
      }
      if (range) {
        const first = range.startContainer.parentElement;
        if (!first) return;
        for (const section of sections) if (range.intersectsNode(section)) revealSection(section);
        if (window.CSS?.highlights && typeof Highlight !== "undefined") {
          CSS.highlights.set(passageHighlight, new Highlight(range));
        } else {
          const selected = window.getSelection();
          selected?.removeAllRanges();
          selected?.addRange(range);
        }
        first.scrollIntoView({ block: "center" });
      } else {
        let targetId: string;
        try {
          targetId = decodeURIComponent(hash.slice(1));
        } catch {
          return;
        }
        const target = document.getElementById(targetId) ?? document.getElementById(hash.slice(1));
        if (target && body.contains(target)) {
          revealSection(target);
          target.scrollIntoView();
        }
      }
      updateActive();
    }
    function updateSelection() {
      const selected = window.getSelection();
      if (!body || !selected?.rangeCount) {
        setSelection(undefined);
        return;
      }
      const range = selected.getRangeAt(0);
      const fragment = passageFragment(body, range, fingerprint);
      if (!fragment) {
        setSelection(undefined);
        return;
      }
      const rect = range.getBoundingClientRect();
      setSelection({
        fragment,
        left: Math.max(8, Math.min(rect.left, window.innerWidth - (onComment ? 290 : 160))),
        top: rect.top > 92 ? rect.top - 48 : rect.bottom + 6,
      });
    }
    const onScroll = () => {
      setSelection(undefined);
      updateActive();
    };
    openTarget();
    window.addEventListener("hashchange", openTarget);
    window.addEventListener("scroll", onScroll, { passive: true });
    document.addEventListener("selectionchange", updateSelection);
    return () => {
      window.removeEventListener("hashchange", openTarget);
      window.removeEventListener("scroll", onScroll);
      document.removeEventListener("selectionchange", updateSelection);
      window.CSS?.highlights?.delete(passageHighlight);
    };
  }, [article, source, fingerprint, onComment]);

  function jumpToSection(id: string) {
    const section = document.getElementById(id);
    if (section) {
      revealSection(section);
      section.scrollIntoView();
    }
    setOutlineOpen(false);
  }

  function commentSelection() {
    if (!selection || !onComment) return;
    onComment(selection.fragment);
    window.getSelection()?.removeAllRanges();
    setSelection(undefined);
  }

  async function linkSelection() {
    if (!selection) return;
    window.location.hash = selection.fragment;
    window.getSelection()?.removeAllRanges();
    setSelection(undefined);
    try {
      await navigator.clipboard.writeText(window.location.href);
      toast.success(t("artifacts.reader.copied"));
    } catch {
      toast.info(t("artifacts.reader.address"));
    }
  }

  return (
    <>
      <header className={`${styles.bar} z-sticky`}>
        <span className={styles.brand}>
          <Image src={uiHref("assets/logos/litellm_monogram.svg")} alt="" width={17} height={17} />
          {productNames.liteLLM}
        </span>
        {outline.length > 0 && (
          <Popover open={outlineOpen} onOpenChange={setOutlineOpen}>
            <PopoverTrigger render={<Button variant="outline" size="sm" />}>
              {t("artifacts.reader.outline")}
            </PopoverTrigger>
            <PopoverContent align="start" className="w-64 gap-0 p-1.5">
              <nav className={styles.outline} aria-label={t("artifacts.reader.outline")}>
                {outline.map(({ id, label, level }) => (
                  <a
                    key={id}
                    href={`#${id}`}
                    aria-current={active === id ? "location" : undefined}
                    style={{ paddingInlineStart: 10 + Math.max(0, level - 2) * 10 }}
                    onClick={() => jumpToSection(id)}
                  >
                    {label}
                  </a>
                ))}
              </nav>
            </PopoverContent>
          </Popover>
        )}
        <span role="note" className={styles.notice}>
          {notice}
        </span>
        {share}
      </header>
      <main className={styles.reader}>
        <h1 className={styles.fallback}>{title}</h1>
        <article ref={article}>
          <Document source={source} policy={policy} requestLink={requestLink} />
        </article>
      </main>
      {selection && (
        <div
          className="fixed z-floating flex items-center gap-1 rounded-lg border bg-background p-1 shadow-md"
          style={{ left: selection.left, top: selection.top }}
          onPointerDown={(event) => event.preventDefault()}
        >
          <Button variant="ghost" size="sm" onClick={() => void linkSelection()}>
            <Link2 />
            {t("artifacts.reader.linkSelection")}
          </Button>
          {onComment && (
            <Button size="sm" onClick={commentSelection}>
              <MessageSquarePlus />
              {t("artifacts.comments.comment")}
            </Button>
          )}
        </div>
      )}
      {stale && (
        <div role="status" className={styles.status}>
          {t("artifacts.reader.stale")}
        </div>
      )}
    </>
  );
}
