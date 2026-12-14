"use strict";
const $ = (id) => document.getElementById(id);
let data,
  selected,
  busy = false,
  filter = "All";
function el(tag, text, cls) {
  const x = document.createElement(tag);
  x.textContent = text;
  if (cls) x.className = cls;
  return x;
}
async function api(url, body) {
  const res = await fetch(
    "/api/" + url,
    body
      ? {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
            "X-Demo-Session": data.nonce,
          },
          body: JSON.stringify(body),
        }
      : {},
  );
  const payload = await res.json();
  if (!res.ok)
    throw new Error(
      typeof payload.detail === "string" ? payload.detail : "Request failed",
    );
  return payload;
}
function render() {
  const filtered = data.agents.filter(
    (a) => filter === "All" || a.state === filter,
  );
  const current = filtered.find((a) => a.key === selected) || filtered[0];
  if (current?.key !== selected) $("result").replaceChildren();
  selected = current?.key;
  $("cards").replaceChildren();
  for (const a of filtered) {
    const btn = el("button", "", "card" + (a === current ? " active" : ""));
    btn.disabled = busy;
    btn.setAttribute("aria-pressed", String(a === current));
    const row = el("div", "", "row");
    row.append(el("strong", a.title), el("span", a.state, "badge " + a.state));
    btn.append(row, el("p", a.question), el("code", "MCP  /  " + a.server));
    btn.onclick = () => {
      if (selected !== a.key) $("result").replaceChildren();
      selected = a.key;
      render();
      if (window.innerWidth <= 850)
        $("details").scrollIntoView({ behavior: "smooth" });
    };
    $("cards").append(btn);
  }
  $("details").hidden = !current;
  $("intro").hidden = !!current;
  if (!current) {
    $("cards").textContent = "No matching agents in the current scan.";
    return;
  }
  $("mode").textContent = current.route
    ? "Via LiteLLM"
    : current.state === "Ungoverned"
      ? "Direct AWS"
      : "Unverified";
  $("title").textContent = current.title;
  $("desc").textContent = current.description;
  $("runtime").textContent = current.version
    ? current.id + "  /  v" + current.version
    : "Waiting for inventory";
  $("days").hidden = current.key !== "freight";
  $("discount").hidden = current.key !== "margin";
  $("run").disabled = busy || current.state === "Unknown";
  $("run").textContent = busy
    ? "Running agent…"
    : current.route
      ? "Run via LiteLLM"
      : current.state === "Ungoverned"
        ? "Run directly on AWS"
        : "Awaiting verified scan";
  for (const b of $("filter").children) b.disabled = busy;
}
async function load() {
  if (busy) return;
  try {
    const next = await api("inventory");
    if (busy) return;
    data = next;
    if (!$("sku").options.length)
      for (const [sku, name] of Object.entries(data.products))
        $("sku").add(new Option(name + " · " + sku, sku));
    const label = data.stale
      ? "Stale scan"
      : data.scanning
        ? "Scanning"
        : data.scan
          ? "Last scan " + new Date(data.published).toLocaleTimeString()
          : "First scan pending";
    const count = (x) => data.agents.filter((a) => a.state === x).length;
    $("status").textContent =
      label +
      "  ·  " +
      count("Governed") +
      " governed  ·  " +
      count("Ungoverned") +
      " ungoverned  ·  " +
      count("Unknown") +
      " unknown";
    render();
  } catch (e) {
    $("status").textContent = e.message;
    $("run").disabled = true;
    $("cards").replaceChildren();
    $("details").hidden = true;
    data = null;
  }
}
for (const button of $("filter").children)
  button.onclick = () => {
    if (!data || busy) return;
    filter = button.textContent;
    for (const b of $("filter").children)
      b.classList.toggle("on", b === button);
    render();
  };
$("refresh").onclick = async () => {
  try {
    if (data)
      $("status").textContent = (await api("refresh", {})).queued
        ? "Sync queued…"
        : "A scan or cooldown is active.";
    else await load();
  } catch (e) {
    $("status").textContent = e.message;
  }
};
$("order").oninput = () => $("result").replaceChildren();
$("order").onsubmit = async (event) => {
  event.preventDefault();
  if (!data || busy) return;
  const body = Object.fromEntries(new FormData($("order")));
  for (const k of ["quantity", "days", "discount"]) body[k] = Number(body[k]);
  const output = $("result");
  busy = true;
  render();
  for (const inp of document.querySelectorAll("input,select,#refresh"))
    inp.disabled = true;
  output.replaceChildren(
    el("p", "Connecting to AgentCore. A cold start may take a minute."),
  );
  try {
    const r = await api("run/" + selected, body);
    output.replaceChildren(
      el("h3", r.headline),
      el("p", r.answer),
      el("code", r.path + " · " + r.elapsed + " s · " + r.tokens + " tokens"),
    );
    for (const [i, step] of r.trace.entries()) {
      const box = el("details", "");
      box.open = i === 1;
      box.append(
        el("summary", i + 1 + "  /  " + step.name + " · " + step.ms + " ms"),
        el(
          "pre",
          JSON.stringify({ input: step.input, output: step.output }, null, 2),
        ),
      );
      output.append(box);
    }
    const receipt = el("details", "");
    receipt.append(
      el("summary", "Invocation receipt"),
      el(
        "pre",
        JSON.stringify(
          {
            runtime: r.runtime,
            model: r.engine,
            server: r.server,
            bedrockRequestIds: r.requestIds,
            request: r.call,
          },
          null,
          2,
        ),
      ),
    );
    output.append(receipt);
  } catch (e) {
    output.replaceChildren(el("p", e.message));
  } finally {
    busy = false;
    for (const inp of document.querySelectorAll("input,select,#refresh"))
      inp.disabled = false;
    render();
  }
};
load();
setInterval(load, 10000);
