import { act, fireEvent, renderWithProviders, screen, within } from "@/../tests/test-utils";
import type { ReactNode } from "react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { PageTabs, PageTabsBar, PageTabsList, PageTabsTrigger } from "./Page";

const budgetTabs = (actions: ReactNode) => (
  <PageTabs defaultValue="budgets">
    <PageTabsBar actions={actions} aria-label="Budget views">
      <PageTabsTrigger value="budgets">Budgets</PageTabsTrigger>
      <PageTabsTrigger value="examples">Examples</PageTabsTrigger>
    </PageTabsBar>
  </PageTabs>
);

function renderBar(actions: ReactNode) {
  return renderWithProviders(budgetTabs(actions));
}

describe("PageTabsBar", () => {
  it("should keep the call to action outside the tab list", () => {
    renderBar(<button>Create Budget</button>);

    const tablist = screen.getByRole("tablist", { name: "Budget views" });
    expect(
      within(tablist)
        .getAllByRole("tab")
        .map((tab) => tab.textContent),
    ).toEqual(["Budgets", "Examples"]);
    expect(within(tablist).queryByRole("button", { name: "Create Budget" })).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Create Budget" })).toBeInTheDocument();
  });

  it("should separate the call to action from the tabs", () => {
    renderBar(<button>Create Budget</button>);

    expect(screen.getByRole("separator")).toHaveAttribute("aria-orientation", "vertical");
  });

  it("should render only the tabs when there is no call to action", () => {
    renderBar(false);

    expect(screen.getByRole("tablist", { name: "Budget views" })).toBeInTheDocument();
    expect(screen.queryByRole("button")).not.toBeInTheDocument();
    expect(screen.queryByRole("separator")).not.toBeInTheDocument();
  });

  it("should keep the tab strip's scroll position when the call to action comes and goes", () => {
    const { rerender } = renderBar(false);
    screen.getByRole("tablist", { name: "Budget views" }).scrollLeft = 120;

    rerender(budgetTabs(<button>Create Budget</button>));
    expect(screen.getByRole("tablist", { name: "Budget views" }).scrollLeft).toBe(120);

    rerender(budgetTabs(false));
    expect(screen.getByRole("tablist", { name: "Budget views" }).scrollLeft).toBe(120);
  });
});

describe("PageTabsTrigger", () => {
  it("should still select the tab and run the click handler a page passes to it", () => {
    const onClick = vi.fn();
    renderWithProviders(
      <PageTabs defaultValue="sso">
        <PageTabsList aria-label="Admin settings sections">
          <PageTabsTrigger value="sso">SSO Settings</PageTabsTrigger>
          <PageTabsTrigger value="web-search" onClick={onClick}>
            Web Search Interception
          </PageTabsTrigger>
        </PageTabsList>
      </PageTabs>,
    );

    const tab = screen.getByRole("tab", { name: "Web Search Interception" });
    fireEvent.click(tab);

    expect(tab).toHaveAttribute("aria-selected", "true");
    expect(onClick).toHaveBeenCalledTimes(1);
  });

  const renderAdminTabs = (onClick: () => void) =>
    renderWithProviders(
      <PageTabs defaultValue="sso">
        <PageTabsList aria-label="Admin settings sections">
          <PageTabsTrigger value="sso">SSO Settings</PageTabsTrigger>
          <PageTabsTrigger value="web-search" onClick={onClick}>
            Web Search Interception
          </PageTabsTrigger>
        </PageTabsList>
      </PageTabs>,
    );

  it("should open the tab a double-click is on and run its click handler for both clicks", () => {
    const onClick = vi.fn();
    renderAdminTabs(onClick);

    const tab = screen.getByRole("tab", { name: "Web Search Interception" });
    fireEvent.click(tab, { detail: 1 });
    fireEvent.click(tab, { detail: 2 });

    expect(tab).toHaveAttribute("aria-selected", "true");
    expect(onClick).toHaveBeenCalledTimes(2);
  });

  it("should ignore the second click of a double-click when the strip moved another tab under the pointer", () => {
    const onClick = vi.fn();
    renderAdminTabs(onClick);

    const tabUnderPointer = screen.getByRole("tab", { name: "Web Search Interception" });
    fireEvent.click(tabUnderPointer, { detail: 2 });

    expect(tabUnderPointer).toHaveAttribute("aria-selected", "false");
    expect(screen.getByRole("tab", { name: "SSO Settings" })).toHaveAttribute("aria-selected", "true");
    expect(onClick).not.toHaveBeenCalled();
  });
});

describe("PageTabsList", () => {
  afterEach(() => {
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
  });

  const box = (left: number, right: number) =>
    ({
      left,
      right,
      top: 0,
      bottom: 36,
      x: left,
      y: 0,
      width: right - left,
      height: 36,
      toJSON: () => ({}),
    }) as DOMRect;

  it("should scroll the selected tab back into view when the strip narrows", () => {
    const observed: Array<{ target: Element; callback: ResizeObserverCallback }> = [];
    vi.stubGlobal(
      "ResizeObserver",
      class {
        constructor(private readonly callback: ResizeObserverCallback) {}
        observe(target: Element) {
          observed.push({ target, callback: this.callback });
        }
        unobserve() {}
        disconnect() {}
      },
    );
    renderWithProviders(
      <PageTabs defaultValue="alerting-types">
        <PageTabsList aria-label="Logging sections">
          <PageTabsTrigger value="callbacks">Logging Callbacks</PageTabsTrigger>
          <PageTabsTrigger value="alerting-types">Alerting Types</PageTabsTrigger>
        </PageTabsList>
      </PageTabs>,
    );
    const strip = screen.getByRole("tablist", { name: "Logging sections" });
    const scrollBy = vi.fn();
    strip.scrollBy = scrollBy;
    vi.spyOn(strip, "getBoundingClientRect").mockReturnValue(box(300, 757));
    vi.spyOn(screen.getByRole("tab", { name: "Alerting Types" }), "getBoundingClientRect").mockReturnValue(
      box(670, 770),
    );

    act(() =>
      observed.filter(({ target }) => target === strip).forEach(({ callback }) => callback([], {} as ResizeObserver)),
    );

    expect(scrollBy).toHaveBeenCalledWith({ left: 13 });
  });

  it("should not move the strip when the open tab is clicked again while a neighbor still shows", () => {
    renderWithProviders(
      <PageTabs defaultValue="security">
        <PageTabsList aria-label="Admin settings sections">
          <PageTabsTrigger value="sso">SSO Settings</PageTabsTrigger>
          <PageTabsTrigger value="security">Security Settings</PageTabsTrigger>
          <PageTabsTrigger value="scim">SCIM</PageTabsTrigger>
        </PageTabsList>
      </PageTabs>,
    );
    const strip = screen.getByRole("tablist", { name: "Admin settings sections" });
    const scrollBy = vi.fn();
    strip.scrollBy = scrollBy;
    vi.spyOn(strip, "getBoundingClientRect").mockReturnValue(box(16, 146));
    vi.spyOn(screen.getByRole("tab", { name: "SSO Settings" }), "getBoundingClientRect").mockReturnValue(
      box(-160, -96),
    );
    const openTab = screen.getByRole("tab", { name: "Security Settings" });
    vi.spyOn(openTab, "getBoundingClientRect").mockReturnValue(box(-72, 98));
    vi.spyOn(screen.getByRole("tab", { name: "SCIM" }), "getBoundingClientRect").mockReturnValue(box(122, 160));

    fireEvent.click(openTab);

    expect(openTab).toHaveAttribute("aria-selected", "true");
    expect(scrollBy).not.toHaveBeenCalled();
  });
});
