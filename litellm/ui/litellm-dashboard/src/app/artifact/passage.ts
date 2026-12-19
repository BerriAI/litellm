const PASSAGE = /^#passage-([a-f0-9]{64})-(\d+)-(\d+)$/;

export type PassageOffsets = { start: number; end: number };

export function passageOffsets(article: HTMLElement, range: Range): PassageOffsets | undefined {
  if (range.collapsed || !article.contains(range.commonAncestorContainer) || !range.toString().trim()) return;
  const prefix = range.cloneRange();
  prefix.selectNodeContents(article);
  prefix.setEnd(range.startContainer, range.startOffset);
  const start = prefix.toString().length;
  return { start, end: start + range.toString().length };
}

export function passageHash(fingerprint: string, { start, end }: PassageOffsets): string {
  return `#passage-${fingerprint}-${start}-${end}`;
}

export function passageFragment(article: HTMLElement, range: Range, fingerprint: string): string | undefined {
  const offsets = passageOffsets(article, range);
  return offsets && passageHash(fingerprint, offsets);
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

export function revealSection(element: Element) {
  for (let section = element.closest("details"); section; section = section.parentElement?.closest("details") ?? null) {
    section.open = true;
  }
}
