// usage: node jshots.js <outdir> <port> <traceid> <spanNameRegex> <file> [banner]
const { chromium } = require('/home/yucheng_berri_ai/pw/node_modules/playwright');
const [outdir, port, trace, spanRe, file, banner] = process.argv.slice(2);
(async () => {
  const browser = await chromium.launch();
  const page = await (await browser.newContext({ viewport: { width: 1500, height: 1050 } })).newPage();
  page.setDefaultTimeout(15000);
  await page.goto(`http://127.0.0.1:${port}/trace/${trace}`);
  await page.waitForTimeout(2500);
  const re = new RegExp(spanRe);
  const rows = page.locator('.span-name-wrapper, .span-svc-name, [class*="span-name"]').filter({ hasText: re });
  const n = await rows.count();
  if (n > 0) { await rows.first().click(); await page.waitForTimeout(800); }
  const tags = page.getByText(/^Tags/).first();
  if (await tags.count()) { await tags.click().catch(() => {}); await page.waitForTimeout(800); }
  const stamped = page.getByText('litellm.metadata.spend_logs_metadata.caller_tag').first();
  if (await stamped.count()) { await stamped.evaluate(e => e.scrollIntoView({ block: 'start' })); }
  else { await page.evaluate(() => { document.querySelectorAll('.KeyValueTable, [class*="KeyValueTable"]').forEach(t => { let p = t; while (p) { if (p.scrollHeight > p.clientHeight + 5) { p.scrollTop = p.scrollHeight; } p = p.parentElement; } }); }); }
  await page.waitForTimeout(500);
  if (banner) {
    await page.evaluate((t) => { const el = document.createElement('div'); el.style.cssText = 'position:fixed;left:0;right:0;bottom:0;z-index:99999;background:#111;color:#fff;font:600 16px system-ui;padding:10px 16px'; el.textContent = t; document.body.appendChild(el); }, banner);
  }
  await page.screenshot({ path: `${outdir}/${file}`, fullPage: false });
  console.log('shot', file, 'rows', n);
  await browser.close();
})().catch(e => { console.error(e); process.exit(1); });
