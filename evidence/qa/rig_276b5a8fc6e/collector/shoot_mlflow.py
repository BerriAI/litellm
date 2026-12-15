"""usage: shoot_mlflow.py <mlflow base> <out dir> name=mlflow_trace_id...  Opens each trace in the MLflow UI with the server span's Attributes tab and screenshots it."""
import sys
from playwright.sync_api import sync_playwright

base, out = sys.argv[1], sys.argv[2]
shots = [tuple(a.split("=", 1)) for a in sys.argv[3:]]
MARK = """() => {
  const rows = [...document.querySelectorAll('span')].filter(e => e.childElementCount === 0 && /^[a-z_]+(\\.[a-z_]+)+$/.test(e.textContent.trim()));
  const keyRow = e => e.parentElement && e.parentElement.parentElement;
  const found = [];
  for (const e of rows) {
    const k = e.textContent.trim(); const r = keyRow(e); if (!r) continue;
    if (k.includes('spend_logs_metadata')) { r.style.outline = '2px solid red'; found.push(k + '=' + r.innerText.split('\\n').slice(1).join(' ').trim()); }
    else if (k === 'http.status_code') { r.style.outline = '2px solid #1f6feb'; found.push(k + '=' + r.innerText.split('\\n').slice(1).join(' ').trim()); }
  }
  return found;
}"""
with sync_playwright() as pw:
    b = pw.chromium.launch(executable_path="<chrome-headless-shell path>")
    for name, trace in shots:
        ctx = b.new_context(viewport={"width": 1500, "height": 1560})
        p = ctx.new_page()
        p.goto(f"{base}/#/experiments/0/traces?selectedEvaluationId={trace}", timeout=90000)
        p.wait_for_function("() => [...document.querySelectorAll('button, [role=tab]')].some(b => b.innerText.trim() === 'Attributes')", timeout=60000)
        p.wait_for_timeout(1500)
        p.wait_for_timeout(10000)
        for label in ("Close guidance", "Close"):
            p.evaluate("l => { const b = document.querySelector(`button[aria-label=\"${l}\"]`); if (b) b.click(); }", label)
            p.wait_for_timeout(700)
        tab = p.locator('button[role="tab"]').filter(has_text="Attributes").first
        for _ in range(10):
            if tab.get_attribute("aria-selected") == "true" and p.get_by_text("http.scheme", exact=True).count():
                break
            box = tab.bounding_box()
            p.mouse.click(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
            p.wait_for_timeout(1500)
        p.get_by_text("http.scheme", exact=True).first.wait_for(timeout=30000)
        assert tab.get_attribute("aria-selected") == "true", name
        p.wait_for_timeout(1500)
        assert tab.get_attribute("aria-selected") == "true", name + " reset"
        p.wait_for_timeout(1500)
        print(name, trace, p.evaluate(MARK), flush=True)
        p.screenshot(path=f"{out}/{name}.png")
        ctx.close()
    b.close()
