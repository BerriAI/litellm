export type Span = { readonly left: number; readonly right: number };

export type Toward = "travel" | "nearest";

export type TabReveal = {
  readonly strip: Span;
  readonly tab: Span;
  readonly previous?: Span;
  readonly next?: Span;
  readonly startMargin: number;
  readonly endMargin: number;
  readonly toward: Toward;
};

const NEIGHBOR_PEEK_PX = 24;

const clamp = (value: number, low: number, high: number): number => Math.max(low, Math.min(value, high));

export const scrollToReveal = ({ strip, tab, previous, next, startMargin, endMargin, toward }: TabReveal): number => {
  const fitEnd = tab.right + endMargin - strip.right;
  const fitStart = tab.left - startMargin - strip.left;
  if (fitEnd <= fitStart) return clamp(0, fitEnd, fitStart);

  const showNext = next ? next.left + NEIGHBOR_PEEK_PX - strip.right : tab.right - strip.right;
  const keepPrevious = previous ? previous.right - NEIGHBOR_PEEK_PX - strip.left : tab.left - strip.left;
  const forward = tab.left + tab.right > strip.left + strip.right;
  const travelTarget = forward ? fitEnd : fitStart;
  if (showNext <= keepPrevious) return clamp(toward === "travel" ? travelTarget : 0, showNext, keepPrevious);

  const travelsToNext = forward ? next !== undefined : previous === undefined;
  if (toward === "travel") return travelsToNext ? showNext : keepPrevious;
  const tabOnScreen = Math.min(tab.right, strip.right) - Math.max(tab.left, strip.left) >= NEIGHBOR_PEEK_PX;
  const nextShows = next !== undefined && showNext <= 0;
  const previousShows = previous !== undefined && keepPrevious >= 0;
  if (tabOnScreen && (nextShows || previousShows)) return 0;
  return next ? showNext : keepPrevious;
};

const spanAt = (tabs: readonly HTMLElement[], index: number): Span | undefined =>
  index >= 0 && index < tabs.length ? tabs[index].getBoundingClientRect() : undefined;

const revealTab = (tab: HTMLElement, toward: Toward): void => {
  const strip = tab.closest<HTMLElement>('[role="tablist"]');
  if (!strip) return;
  const tabs = Array.from(strip.querySelectorAll<HTMLElement>('[role="tab"]'));
  const index = tabs.indexOf(tab);
  const margins = getComputedStyle(tab);
  const reveal: TabReveal = {
    strip: strip.getBoundingClientRect(),
    tab: tab.getBoundingClientRect(),
    previous: spanAt(tabs, index - 1),
    next: spanAt(tabs, index + 1),
    startMargin: parseFloat(margins.scrollMarginLeft) || 0,
    endMargin: parseFloat(margins.scrollMarginRight) || 0,
    toward,
  };
  const distance = scrollToReveal(reveal);
  if (distance !== 0) strip.scrollBy({ left: distance });
};

const isSelected = (tab: HTMLElement): boolean => tab.getAttribute("aria-selected") === "true";

export const revealClickedTab = (tab: HTMLElement): void => revealTab(tab, isSelected(tab) ? "nearest" : "travel");

export const isRepeatClickOnUnselectedTab = (click: {
  readonly detail: number;
  readonly currentTarget: HTMLElement;
}): boolean => click.detail > 1 && !isSelected(click.currentTarget);

export const revealSelectedTab = (strip: HTMLElement): void => {
  const selected = strip.querySelector<HTMLElement>('[role="tab"][aria-selected="true"]');
  if (selected) revealTab(selected, "nearest");
};
