// Headless screenshots of the local Langfuse UI in its own browser instance (not the shared Playwright window).
// Usage: node lfshot.js <out dir> <search text> <png name> [<search text> <png name> ...]
// Signs in with the round's throwaway local Langfuse user, opens the project's Observations table, searches the text,
// and saves one screenshot per search.
const fs = require("fs");
const { chromium } = require(process.env.PW_CORE);
const S = "/private/tmp/claude-501/-Users-yucheng/48f7546b-b4b2-44fa-aa5b-9de4487efbcf/scratchpad/qa5r";
const env = Object.fromEntries(fs.readFileSync(`${S}/sec/lf.env`, "utf8").split("\n").filter((l) => l.includes("="))
  .map((l) => [l.slice(0, l.indexOf("=")), l.slice(l.indexOf("=") + 1)]));
const [outDir, ...rest] = process.argv.slice(2);
const BASE = "http://localhost:25405";

(async () => {
  const browser = await chromium.launch({ headless: true });
  const page = await browser.newPage({ viewport: { width: 1600, height: 900 } });
  await page.goto(`${BASE}/auth/sign-in`);
  await page.fill("input[name=email]", "qa5x58679@example.com");
  await page.fill("input[type=password]", env.LF_USER_PW);
  await page.click("button[type=submit]");
  await page.waitForURL((u) => !u.toString().includes("sign-in"), { timeout: 60000 });
  for (let i = 0; i < rest.length; i += 2) {
    const [text, name] = [rest[i], rest[i + 1]];
    await page.goto(`${BASE}/project/qa5x58679/observations`);
    await page.waitForTimeout(5000);
    const box = page.getByPlaceholder(/search/i).first();
    await box.fill(text);
    await box.press("Enter");
    await page.waitForTimeout(6000);
    await page.screenshot({ path: `${outDir}/${name}` });
    console.log("saved", name);
    if (process.env.OPEN_ROW === "1" && (await page.locator("tbody tr").count()) > 0 && !(await page.getByText("No results.").count())) {
      await page.locator("tbody tr").first().locator("td").nth(3).click();
      await page.waitForTimeout(6000);
      await page.screenshot({ path: `${outDir}/${name.replace(".png", "-detail.png")}` });
      console.log("saved", name.replace(".png", "-detail.png"));
    }
  }
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
