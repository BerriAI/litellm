export type Span = { readonly left: number; readonly right: number };

export const scrollToReveal = (strip: Span, tab: Span, startMargin: number, endMargin: number): number => {
  const pastEnd = tab.right + endMargin - strip.right;
  const pastStart = strip.left - (tab.left - startMargin);
  if (pastEnd > 0) return Math.min(pastEnd, tab.left - strip.left);
  if (pastStart > 0) return -Math.min(pastStart, strip.right - tab.right);
  return 0;
};

export const revealTab = (tab: HTMLElement): void => {
  const strip = tab.closest<HTMLElement>('[role="tablist"]');
  if (!strip) return;
  const margins = getComputedStyle(tab);
  const distance = scrollToReveal(
    strip.getBoundingClientRect(),
    tab.getBoundingClientRect(),
    parseFloat(margins.scrollMarginLeft) || 0,
    parseFloat(margins.scrollMarginRight) || 0,
  );
  if (distance !== 0) strip.scrollBy({ left: distance });
};

export const isRepeatClickOnUnselectedTab = (click: {
  readonly detail: number;
  readonly currentTarget: HTMLElement;
}): boolean => click.detail > 1 && click.currentTarget.getAttribute("aria-selected") !== "true";

export const revealSelectedTab = (strip: HTMLElement): void => {
  const selected = strip.querySelector<HTMLElement>('[role="tab"][aria-selected="true"]');
  if (selected) revealTab(selected);
};
