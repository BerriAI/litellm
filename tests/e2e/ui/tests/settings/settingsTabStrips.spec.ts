import { test, expect } from "@playwright/test";
import type { Locator } from "@playwright/test";
import { ADMIN_STORAGE_PATH } from "../../constants";
import { Page } from "../../fixtures/pages";
import { navigateToPage } from "../../helpers/navigation";

const END_FADE_PX = 40;
const STRIP_WIDTH_PX = 360;
const NARROW_STRIP_WIDTH_PX = 250;
const NARROWEST_STRIP_WIDTH_PX = 130;
const NEIGHBOR_VISIBLE_PX = 20;

type TabUnderFade = { name: string; x: number; y: number };

const firstTabUnderEndFade = (strip: Locator): Promise<TabUnderFade | null> =>
  strip.evaluate((list, fade) => {
    const edge = list.getBoundingClientRect().right;
    const tab = Array.from(list.querySelectorAll<HTMLElement>('[role="tab"]')).find((candidate) => {
      const box = candidate.getBoundingClientRect();
      return box.left < edge - 1 && box.right > edge - fade + 1;
    });
    if (!tab) return null;
    const box = tab.getBoundingClientRect();
    return {
      name: tab.textContent ?? "",
      x: box.left + Math.min(8, (edge - box.left) / 2),
      y: box.top + box.height / 2,
    };
  }, END_FADE_PX);

const pointInEndFadeOfTabWithNext = (strip: Locator): Promise<TabUnderFade | null> =>
  strip.evaluate((list, fade) => {
    const edge = list.getBoundingClientRect().right;
    const tabs = Array.from(list.querySelectorAll<HTMLElement>('[role="tab"]'));
    const tab = tabs.slice(0, -1).find((candidate) => {
      const box = candidate.getBoundingClientRect();
      return box.left < edge - 4 && box.right > edge - fade + 4;
    });
    if (!tab) return null;
    const box = tab.getBoundingClientRect();
    return {
      name: tab.textContent ?? "",
      x: (Math.max(box.left, edge - fade) + Math.min(box.right, edge)) / 2,
      y: box.top + box.height / 2,
    };
  }, END_FADE_PX);

type VisiblePart = { width: number; x: number; y: number };

const visiblePartOfTab = (strip: Locator, index: number): Promise<VisiblePart> =>
  strip.evaluate((list, tabIndex) => {
    const bounds = list.getBoundingClientRect();
    const box = list.querySelectorAll<HTMLElement>('[role="tab"]')[tabIndex].getBoundingClientRect();
    const left = Math.max(box.left, bounds.left);
    const right = Math.min(box.right, bounds.right);
    return { width: right - left, x: (left + right) / 2, y: box.top + box.height / 2 };
  }, index);

const isClearOfEndFade = async (strip: Locator, tab: Locator): Promise<boolean> => {
  const list = await strip.elementHandle();
  return tab.evaluate(
    (element, [bounds, fade]) => {
      const scroller = bounds as HTMLElement;
      const box = element.getBoundingClientRect();
      const edges = scroller.getBoundingClientRect();
      const atScrollEnd = scroller.scrollLeft + scroller.clientWidth >= scroller.scrollWidth - 1;
      const fadeAtEdge = atScrollEnd && CSS.supports("animation-timeline: scroll()") ? 0 : (fade as number);
      return box.left >= edges.left - 1 && box.right <= edges.right - fadeAtEdge + 1;
    },
    [list, END_FADE_PX] as const,
  );
};

const strips = [
  { page: Page.AdminPanel, title: "Admin Settings", oneTab: "UI Settings" },
  { page: Page.RouterSettings, title: "Router Settings", oneTab: "Fallbacks" },
  { page: Page.LoggingAndAlerts, title: "Logging & Alerts", oneTab: "Logging Callbacks" },
];

const narrowWalkStrips = [...strips, { page: Page.Guardrails, title: "Guardrails", oneTab: "Guardrail Garden" }];

test.describe("Settings tab strips", () => {
  test.use({ storageState: ADMIN_STORAGE_PATH, viewport: { width: 800, height: 900 } });

  for (const { page: settingsPage, title, oneTab } of strips) {
    for (const stripWidth of [STRIP_WIDTH_PX, NARROW_STRIP_WIDTH_PX]) {
      test(`a mouse alone reaches every ${title} tab in a ${stripWidth}px strip`, async ({ page }) => {
        await navigateToPage(page, settingsPage);
        const strip = page.getByRole("tablist").filter({ has: page.getByRole("tab", { name: oneTab, exact: true }) });
        const tabs = strip.getByRole("tab");
        await expect(tabs.first()).toBeVisible();
        await strip.evaluate((list, width) => {
          list.style.maxWidth = `${width}px`;
        }, stripWidth);
        expect(
          await firstTabUnderEndFade(strip),
          `some ${title} tab should start under the end fade in a ${stripWidth}px strip`,
        ).not.toBeNull();

        const tabCount = await tabs.count();
        for (let clicks = 0; clicks < tabCount; clicks++) {
          const edgeTab = await firstTabUnderEndFade(strip);
          if (!edgeTab) break;
          await page.mouse.click(edgeTab.x, edgeTab.y);
          const clicked = strip.getByRole("tab", { name: edgeTab.name, exact: true });
          await expect(clicked).toHaveAttribute("aria-selected", "true");
          await expect
            .poll(() => isClearOfEndFade(strip, clicked), { message: `${edgeTab.name} ends clear of the end fade` })
            .toBe(true);
        }

        await expect
          .poll(() => isClearOfEndFade(strip, tabs.last()), {
            message: `the last ${title} tab ends clear of the end fade`,
          })
          .toBe(true);
      });
    }

    test(`a double-click on a ${title} tab under the end fade opens that tab`, async ({ page }) => {
      await navigateToPage(page, settingsPage);
      const strip = page.getByRole("tablist").filter({ has: page.getByRole("tab", { name: oneTab, exact: true }) });
      await expect(strip.getByRole("tab").first()).toBeVisible();
      await strip.evaluate((list, width) => {
        list.style.maxWidth = `${width}px`;
      }, STRIP_WIDTH_PX);
      const edgeTab = await pointInEndFadeOfTabWithNext(strip);
      expect(edgeTab, `some ${title} tab with another after it should sit under the end fade`).not.toBeNull();
      if (!edgeTab) return;

      await page.mouse.dblclick(edgeTab.x, edgeTab.y);

      await expect(strip.getByRole("tab", { name: edgeTab.name, exact: true })).toHaveAttribute(
        "aria-selected",
        "true",
      );
    });

    test(`the open ${title} tab shows whole again when its strip narrows`, async ({ page }) => {
      await navigateToPage(page, settingsPage);
      const strip = page.getByRole("tablist").filter({ has: page.getByRole("tab", { name: oneTab, exact: true }) });
      const tabs = strip.getByRole("tab");
      await expect(tabs.first()).toBeVisible();
      const secondTab = await visiblePartOfTab(strip, 1);
      await page.mouse.click(secondTab.x, secondTab.y);
      await expect(tabs.nth(1)).toHaveAttribute("aria-selected", "true");
      const tabWidth = await tabs.nth(1).evaluate((tab) => tab.getBoundingClientRect().width);
      const roomBesideOneNeighbor = Math.ceil(tabWidth) + 60;
      await page.addStyleTag({
        content: `[role="tablist"]:has([role="tab"]) { max-width: ${roomBesideOneNeighbor}px; }`,
      });
      await strip.evaluate((list) => {
        const tab = list.querySelectorAll<HTMLElement>('[role="tab"]')[1].getBoundingClientRect();
        list.scrollLeft += tab.right - 40 - list.getBoundingClientRect().left;
      });
      expect((await visiblePartOfTab(strip, 1)).width, "the open tab should start out cut off").toBeLessThan(
        tabWidth - 1,
      );
      await page.addStyleTag({
        content: `[role="tablist"]:has([role="tab"]) { max-width: ${roomBesideOneNeighbor - 1}px; }`,
      });

      await expect
        .poll(async () => (await visiblePartOfTab(strip, 1)).width, {
          message: `the open ${title} tab should show whole after the strip narrows`,
        })
        .toBeGreaterThanOrEqual(tabWidth - 1);
    });
  }

  test("the Guardrails tab strip is as tall in a narrow window as in a wide one", async ({ page }) => {
    await navigateToPage(page, Page.Guardrails);
    const strip = page
      .getByRole("tablist")
      .filter({ has: page.getByRole("tab", { name: "Guardrail Garden", exact: true }) });
    await expect(strip).toBeVisible();
    const heightsOf = async (tabName: string) => {
      await strip.getByRole("tab", { name: tabName, exact: true }).click();
      await page.setViewportSize({ width: 1440, height: 900 });
      const wide = await strip.evaluate((list) => list.getBoundingClientRect().height);
      await page.setViewportSize({ width: 800, height: 900 });
      const narrow = await strip.evaluate((list) => list.getBoundingClientRect().height);
      return { wide, narrow };
    };
    for (const tabName of ["Guardrail Garden", "Guardrails"]) {
      const { wide, narrow } = await heightsOf(tabName);
      expect(narrow, `the strip on the ${tabName} tab should keep its height in a narrow window`).toBe(wide);
    }
  });

  for (const { page: settingsPage, title, oneTab } of narrowWalkStrips) {
    test(`a mouse alone steps to every ${title} tab and back in a ${NARROWEST_STRIP_WIDTH_PX}px strip`, async ({
      page,
    }) => {
      await navigateToPage(page, settingsPage);
      const strip = page.getByRole("tablist").filter({ has: page.getByRole("tab", { name: oneTab, exact: true }) });
      const tabs = strip.getByRole("tab");
      await expect(tabs.first()).toBeVisible();
      await page.addStyleTag({
        content: `[role="tablist"]:has([role="tab"]) { max-width: ${NARROWEST_STRIP_WIDTH_PX}px; }`,
      });

      const tabCount = await tabs.count();
      const openIndex = await tabs.evaluateAll((all) =>
        all.findIndex((tab) => tab.getAttribute("aria-selected") === "true"),
      );
      const stepTo = async (index: number) => {
        await expect
          .poll(async () => (await visiblePartOfTab(strip, index)).width, {
            message: `tab ${index} of ${title} should peek into the strip before the click`,
          })
          .toBeGreaterThanOrEqual(NEIGHBOR_VISIBLE_PX);
        const target = await visiblePartOfTab(strip, index);
        await page.mouse.click(target.x, target.y);
        await expect(tabs.nth(index)).toHaveAttribute("aria-selected", "true");
      };
      for (let index = openIndex + 1; index < tabCount; index++) await stepTo(index);
      for (let index = tabCount - 2; index >= 0; index--) await stepTo(index);
    });
  }
});
