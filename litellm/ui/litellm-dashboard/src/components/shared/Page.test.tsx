import { fireEvent, renderWithProviders, screen, within } from "@/../tests/test-utils";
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
  afterEach(() => {
    vi.restoreAllMocks();
  });

  function renderStrip(onSecondClick?: () => void) {
    return renderWithProviders(
      <PageTabs defaultValue="sso">
        <PageTabsList aria-label="Admin settings sections">
          <PageTabsTrigger value="sso">SSO Settings</PageTabsTrigger>
          <PageTabsTrigger value="web-search" onClick={onSecondClick}>
            Web Search Interception
          </PageTabsTrigger>
        </PageTabsList>
      </PageTabs>,
    );
  }

  it("should scroll a clicked tab fully into view inside the tab strip", () => {
    const scrollIntoView = vi.spyOn(Element.prototype, "scrollIntoView");
    renderStrip();

    const tab = screen.getByRole("tab", { name: "Web Search Interception" });
    fireEvent.click(tab);

    expect(tab).toHaveAttribute("aria-selected", "true");
    expect(scrollIntoView.mock.contexts).toContain(tab);
    expect(scrollIntoView).toHaveBeenCalledWith({ block: "nearest", inline: "nearest" });
  });

  it("should still run the click handler a page passes to the tab", () => {
    const onSecondClick = vi.fn();
    renderStrip(onSecondClick);

    fireEvent.click(screen.getByRole("tab", { name: "Web Search Interception" }));

    expect(onSecondClick).toHaveBeenCalledTimes(1);
  });
});
