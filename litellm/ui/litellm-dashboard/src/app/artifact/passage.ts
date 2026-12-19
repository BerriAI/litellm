import type { components } from "@/lib/http/schema";

export type Anchor = components["schemas"]["CommentAnchor"];

const PASSAGE = /^#passage-([a-f0-9]{64})-(\d+)-(\d+)$/;

export function passageFragment(article: HTMLElement, range: Range, fingerprint: string): string | undefined {
  if (range.collapsed || !article.contains(range.commonAncestorContainer) || !range.toString().trim()) return;
  const prefix = range.cloneRange();
  prefix.selectNodeContents(article);
  prefix.setEnd(range.startContainer, range.startOffset);
  const start = prefix.toString().length;
  return `#passage-${fingerprint}-${start}-${start + range.toString().length}`;
}

export function passageRange(article: HTMLElement, hash: string, fingerprint: string): Range | "stale" | undefined {
  const parts = PASSAGE.exec(hash);
  if (!parts) return;
  if (parts[1] !== fingerprint) return "stale";
  const start = Number(parts[2]);
  const end = Number(parts[3]);
  if (!Number.isSafeInteger(end) || start >= end) return;
  const walker = document.createTreeWalker(article, NodeFilter.SHOW_TEXT);
  const range = document.createRange();
  let offset = 0;
  for (let node = walker.nextNode(); node; node = walker.nextNode()) {
    const next = offset + (node.textContent?.length ?? 0);
    if (start >= offset && start < next) range.setStart(node, start - offset);
    if (end <= next) {
      range.setEnd(node, end - offset);
      return range;
    }
    offset = next;
  }
}

export function selectionAnchor(article: HTMLElement | null, fragment: string): Anchor | undefined {
  const match = PASSAGE.exec(fragment);
  if (!article || !match) return;
  const [, content_hash, from, to] = match;
  const start = Number(from);
  const end = Number(to);
  return { content_hash, start, end, quote: article.textContent.slice(start, end) };
}

export function locateAnchor(article: HTMLElement, anchor: Anchor, fingerprint: string) {
  let { start, end } = anchor;
  const { quote } = anchor;
  if (anchor.content_hash !== fingerprint) {
    // Only comments have the original quote. Ordinary passage links stay revision-specific.
    const text = article.textContent;
    const before = text.lastIndexOf(quote, start);
    const after = text.indexOf(quote, start);
    if (before < 0 && after < 0) return;
    start = after < 0 || (before >= 0 && start - before <= after - start) ? before : after;
    end = start + quote.length;
  }
  const fragment = `#passage-${fingerprint}-${start}-${end}`;
  const range = passageRange(article, fragment, fingerprint);
  if (range && range !== "stale" && range.toString() === quote) return { range, fragment };
}

export function revealSection(element: Element) {
  for (let section = element.closest("details"); section; section = section.parentElement?.closest("details") ?? null) {
    section.open = true;
  }
}
