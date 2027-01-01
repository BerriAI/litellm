import { expect, test, type Locator } from "@playwright/test";
import { ADMIN_STORAGE_PATH } from "../../constants";

test.describe("Models and Endpoints responsive header", () => {
  test.use({
    storageState: ADMIN_STORAGE_PATH,
    viewport: { width: 900, height: 720 },
  });

  test("keeps the settings menu on the tabs row and the refresh action fully visible", async ({ page }) => {
    await page.goto("/ui");
    await page.getByRole("complementary").getByRole("link", { name: "Model Management" }).click();

    const boxOf = async (locator: Locator, name: string) => {
      await expect(locator).toBeVisible();
      const box = await locator.boundingBox();
      expect(box, `${name} has no box`).not.toBeNull();
      return box!;
    };

    const main = page.getByRole("main");
    const settings = main.getByRole("button", { name: "Settings", exact: true });
    const refresh = main.getByRole("button", { name: "Refresh", exact: true });

    for (const [name, control] of [
      ["settings menu", settings],
      ["refresh", refresh],
    ] as const) {
      const box = await boxOf(control, name);
      const contentBox = await boxOf(main, "content area");
      expect(box.x, `${name} is cut off by the left edge of the content area`).toBeGreaterThanOrEqual(contentBox.x);
      expect(box.x + box.width, `${name} is cut off by the right edge of the content area`).toBeLessThanOrEqual(
        contentBox.x + contentBox.width,
      );
      await expect(control).toBeInViewport({ ratio: 1 });
      await control.click({ trial: true });
    }

    const settingsBox = await boxOf(settings, "settings menu");
    const tabsBox = await boxOf(page.getByRole("tablist"), "tabs");
    const settingsCenterY = settingsBox.y + settingsBox.height / 2;
    expect(settingsCenterY, "settings menu sits above the tabs row").toBeGreaterThan(tabsBox.y);
    expect(settingsCenterY, "settings menu wrapped onto its own row below the tabs").toBeLessThan(
      tabsBox.y + tabsBox.height,
    );
  });
});
