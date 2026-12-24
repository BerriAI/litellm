import { expect, test } from "@playwright/test";

test("opening a passage link highlights the selected words in the published document", async ({
  page,
}) => {
  const id = "sample-report";
  await page.route(
    (url) =>
      url.pathname.endsWith("/public/artifact") &&
      url.searchParams.get("artifact_id") === id,
    (route) =>
      route.fulfill({
        json: {
          artifact_id: id,
          title: "Rollout notes",
          owner_user_id: "author",
          can_edit: false,
          source: {
            format: "markdown",
            content: "# Rollout notes\n\nKeep the **canary** at ten percent.",
          },
          content_hash: "a".repeat(64),
        },
      }),
  );
  await page.goto(`/ui/artifact?id=${id}`);
  const phrase = page.getByText("canary", { exact: true });
  await phrase.evaluate((element) => {
    const range = document.createRange();
    range.selectNodeContents(element);
    const selection = window.getSelection()!;
    selection.removeAllRanges();
    selection.addRange(range);
  });
  await page.getByRole("button", { name: "Link to selection" }).click();
  await expect(page).toHaveURL(/#passage-/);
  await page.reload();
  await expect
    .poll(() =>
      phrase.evaluate((element) =>
        Array.from(CSS.highlights.entries()).some(
          ([name, ranges]) =>
            Array.from(ranges).some(
              (range) => range.toString() === element.textContent,
            ) &&
            getComputedStyle(element, `::highlight(${name})`)
              .backgroundColor !== "rgba(0, 0, 0, 0)",
        ),
      ),
    )
    .toBe(true);
});
