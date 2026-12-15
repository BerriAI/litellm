// Log in to the Admin UI, open the Logs page, search one request id, open the one row it leaves, switch the
// Request & Response panel to JSON, box it in red, and screenshot that panel and the drawer around it.
// usage: node shots_json.js <port> <request id> <out.png> [comma-separated keys to box, default prompt:,original_response:]
// (the proxy port forwarded to this Mac with cvm tunnel)
const { chromium } = require('/Users/yucheng/.agents/skills/litellm-brand-visuals/node_modules/playwright-core');
const [port, rid, out, keys] = process.argv.slice(2);
const words = keys ? keys.split(',') : ['prompt:', 'original_response:'];
const U = `http://127.0.0.1:${port}`;
(async () => {
  const browser = await chromium.launch({ executablePath: '/Users/yucheng/Library/Caches/ms-playwright/chromium_headless_shell-1259/chrome-headless-shell-mac-arm64/chrome-headless-shell' });
  const context = await browser.newContext({ viewport: { width: 1600, height: 3000 } });
  const page = await context.newPage();
  page.setDefaultTimeout(15000);
  await page.goto(`${U}/ui/`, { waitUntil: 'networkidle' });
  await page.waitForTimeout(1500);
  await page.getByPlaceholder(/username/i).first().fill('admin');
  await page.locator('input[type=password]').first().fill('sk-<rig master key>');
  await page.getByRole('button', { name: 'Login', exact: true }).click();
  await page.waitForTimeout(5000);
  await page.goto(`${U}/ui/?page=logs`, { waitUntil: 'networkidle' });
  await page.waitForTimeout(4000);
  await page.getByPlaceholder(/search logs by id/i).first().fill(rid);
  await page.waitForTimeout(6000);
  console.log('rows after search:', await page.locator('tbody tr').count());
  await page.locator('tbody tr').first().click();
  await page.waitForTimeout(5000);
  const header = await page.evaluate(() => document.body.innerText.match(/x-litellm-call-id:\s*\S+/)?.[0]);
  console.log('drawer header:', header);
  await page.getByText('JSON', { exact: true }).first().click();
  await page.waitForTimeout(2000);
  const panel = await page.evaluateHandle(() => [...document.querySelectorAll('div,section')]
    .filter((e) => (e.innerText || '').includes('Request & Response') && (e.innerText || '').includes('"'))
    .sort((a, b) => a.innerText.length - b.innerText.length)[0]);
  const text = await page.evaluate((e) => e ? e.innerText : '', panel);
  console.log('panel JSON text, up to original_response:\n' + text.slice(0, text.indexOf('additional_headers')));
  const clip = await page.evaluate(([p, words]) => {
    for (const e of p.querySelectorAll('*')) {
      const st = getComputedStyle(e);
      if (['auto', 'scroll'].includes(st.overflowY) || st.maxHeight !== 'none') { e.style.maxHeight = 'none'; e.style.overflow = 'visible'; e.style.height = 'auto'; }
    }
    const leaf = (word) => [...p.querySelectorAll('*')].filter((e) => (e.innerText || '').trim().startsWith(word))
      .sort((a, b) => a.innerText.length - b.innerText.length)[0];
    const marks = words.map(leaf).filter(Boolean);
    for (const m of marks) { m.style.outline = '3px solid #e00'; m.style.outlineOffset = '1px'; }
    p.style.outline = '2px solid #999';
    const pr = p.getBoundingClientRect(), bottom = Math.max(...marks.map((m) => m.getBoundingClientRect().bottom));
    return { x: pr.left + window.scrollX - 8, y: pr.top + window.scrollY - 8, width: pr.width + 16, height: bottom - pr.top + 40, found: marks.length };
  }, [panel, words]);
  console.log('outlined lines found:', clip.found);
  await page.waitForTimeout(800);
  await page.screenshot({ path: out, fullPage: true, clip: { x: clip.x, y: clip.y, width: clip.width, height: clip.height } });
  await context.close(); await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
