// Log in to the Admin UI, open the Logs page, search one request id, open its details, box Metrics and
// Request & Response in red, and screenshot the page. usage: NODE_PATH=~/pw/node_modules node shots.js <port> <request id> <out.png>
const { chromium } = require('playwright');
const [port, rid, out] = process.argv.slice(2);
const U = `http://127.0.0.1:${port}`;
(async () => {
  const browser = await chromium.launch();
  const context = await browser.newContext({ viewport: { width: 1600, height: 1100 } });
  const page = await context.newPage();
  page.setDefaultTimeout(15000);
  await page.goto(`${U}/ui/`, { waitUntil: 'networkidle' });
  await page.waitForTimeout(1500);
  await page.getByPlaceholder(/username/i).first().fill('admin');
  await page.locator('input[type=password]').first().fill('<redacted>');
  await page.getByRole('button', { name: 'Login', exact: true }).click();
  await page.waitForTimeout(5000);
  await page.goto(`${U}/ui/?page=logs`, { waitUntil: 'networkidle' });
  await page.waitForTimeout(4000);
  await page.getByPlaceholder(/search logs by id/i).first().fill(rid);
  await page.waitForTimeout(5000);
  await page.locator('tbody tr', { hasText: rid.slice(0, 14) }).first().click();
  await page.waitForTimeout(5000);
  const body = await page.evaluate(() => document.body.innerText);
  console.log('drawer shows request id:', body.includes(rid));
  await page.evaluate(() => {
    const pick = (...words) => [...document.querySelectorAll('div,section')]
      .filter((e) => words.every((w) => (e.innerText || '').includes(w)))
      .sort((a, b) => a.innerText.length - b.innerText.length)[0];
    for (const e of [pick('Metrics', 'Tokens:', 'Cost:'), pick('Request & Response', 'Input', 'Output')]) {
      if (e) { e.style.outline = '3px solid #e00'; e.style.outlineOffset = '2px'; }
    }
  });
  await page.waitForTimeout(500);
  await page.screenshot({ path: out });
  const i = body.indexOf('Request & Response');
  console.log(body.slice(i, i + 400).replace(/\n+/g, ' | '));
  const m = body.indexOf('Metrics');
  console.log(body.slice(m, m + 300).replace(/\n+/g, ' | '));
  await context.close(); await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
