import { act, fireEvent, renderWithProviders, screen, within } from "@/../tests/test-utils";
import type { ReactNode } from "react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { PageTabs, PageTabsBar, PageTabsList, PageTabsTrigger } from "./Page";

function renderBar(actions: ReactNode) {
  return renderWithProviders(
    <PageTabs defaultValue="budgets">
      <PageTabsBar actions={actions} aria-label="Budget views">
        <PageTabsTrigger value="budgets">Budgets</PageTabsTrigger>
        <PageTabsTrigger value="examples">Examples</PageTabsTrigger>
      </PageTabsBar>
    </PageTabs>,
  );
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
});
