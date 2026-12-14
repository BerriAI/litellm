import {
  teams,
  initialPolicies,
  resolveLayers,
  layersFor,
  stableText,
  etagFor,
  validatePolicy,
  settingsForEditor,
} from "./model.mjs";

const app = document.querySelector("#app");
const dialog = document.querySelector("#publish-dialog");
const escape = (value) =>
  String(value ?? "").replace(
    /[&<>"']/g,
    (char) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[char],
  );
const paths = {
  layers: '<path d="m12 3 9 5-9 5-9-5 9-5ZM3 12l9 5 9-5M3 16l9 5 9-5"/>',
  globe: '<circle cx="12" cy="12" r="9"/><ellipse cx="12" cy="12" rx="4" ry="9"/><path d="M3 12h18"/>',
  users:
    '<path d="M16 21v-2a4 4 0 0 0-4-4H6a4 4 0 0 0-4 4v2m20 0v-2a4 4 0 0 0-3-3.87M16 3.13a4 4 0 0 1 0 7.75"/><circle cx="9" cy="7" r="4"/>',
  lock: '<rect x="5" y="10" width="14" height="11" rx="2"/><path d="M8 10V7a4 4 0 0 1 8 0v3m-4 5v2"/>',
  check: '<path d="m5 12 4 4L19 6"/>',
  plus: '<path d="M12 5v14M5 12h14"/>',
  x: '<path d="m6 6 12 12M6 18 18 6"/>',
  arrow: '<path d="m9 5 7 7-7 7"/>',
  terminal: '<rect x="2" y="4" width="20" height="16" rx="2"/><path d="m6 9 3 3-3 3m6 0h5"/>',
  file: '<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8ZM14 2v6h6M8 13h8M8 17h5"/>',
  copy: '<rect x="8" y="8" width="13" height="13" rx="2"/><path d="M16 8V3H3v13h5"/>',
  key: '<circle cx="8" cy="8" r="5"/><path d="m12 12 9 9m-4-4 3-3m-6 0 3-3"/>',
  box: '<rect x="3" y="3" width="18" height="7" rx="2"/><rect x="3" y="14" width="18" height="7" rx="2"/><path d="M7 6h.01M7 17h.01"/>',
  home: '<path d="m3 10 9-7 9 7v11h-7v-7h-4v7H3Z"/>',
  shield: '<path d="M12 3 3 7v5c0 5 9 9 9 9s9-4 9-9V7Z"/>',
  chart: '<path d="M4 3v18h17M8 16v-4m5 4V8m5 8V5"/>',
  info: '<circle cx="12" cy="12" r="9"/><path d="M12 11v6m0-10h.01"/>',
  code: '<path d="m8 7-5 5 5 5m8-10 5 5-5 5m-3-13-2 20"/>',
  refresh: '<path d="M20 7a9 9 0 1 0 1 9M20 2v6h-6"/>',
};
const icon = (name) => `<svg aria-hidden="true" viewBox="0 0 24 24">${paths[name] || paths.layers}</svg>`;
const button = (label, action, glyph = "", kind = "") =>
  `<button class="button ${kind}" type="button" data-action="${action}">${glyph ? icon(glyph) : ""}${label}</button>`;
let published = initialPolicies();
let version = 1;
try {
  const saved = JSON.parse(sessionStorage.getItem("agent-policy-prototype") || "null");
  if (saved?.policies && Object.keys(initialPolicies()).every((key) => validatePolicy(saved.policies[key]))) {
    published = saved.policies;
    version = Number.isInteger(saved.version) && saved.version > 0 ? saved.version : 1;
  }
} catch {}
let draft = structuredClone(published);
let scope = "support";
let tab = "settings";
let copied = false;
let refreshed = false;
let terminalEntries = [];
let currentEtag = "";
let etagRequest = 0;
let noticeTimer;

const scopeName = () => (scope === "global" ? "Global Base" : teams.find((team) => team.id === scope).name);
const isDirty = () => stableText(draft) !== stableText(published);
const changedScopes = () => Object.keys(draft).filter((key) => stableText(draft[key]) !== stableText(published[key]));
const resolved = (policies = draft) => resolveLayers(layersFor(policies, scope));
const source = (locked = true) => `<span class="source">${locked ? icon("lock") : icon("globe")} Global Base</span>`;
const isLocked = (path) =>
  scope !== "global" && [...resolved().locks.keys()].some((lock) => path === lock || path.startsWith(`${lock}.`));

function notify(message) {
  clearTimeout(noticeTimer);
  document.querySelector(".toast")?.remove();
  const toast = document.createElement("div");
  toast.className = "toast";
  toast.textContent = message;
  document.body.append(toast);
  document.querySelector("#announcement").textContent = message;
  noticeTimer = setTimeout(() => toast.remove(), 4500);
}

function sidebar() {
  const groups = [
    [
      "AI GATEWAY",
      [
        ["home", "Home"],
        ["key", "Virtual Keys"],
        ["box", "Models + Endpoints"],
        ["box", "MCP Servers"],
        ["shield", "Guardrails"],
        ["file", "Policies"],
        ["layers", "Agent policies", true],
      ],
    ],
    [
      "OBSERVABILITY",
      [
        ["chart", "Usage"],
        ["chart", "Logs"],
      ],
    ],
    [
      "ACCESS CONTROL",
      [
        ["users", "Teams"],
        ["users", "Internal Users"],
        ["globe", "Organizations"],
      ],
    ],
  ];
  return `<aside class="sidebar" aria-label="Dashboard context"><div class="brand"><svg class="brand-mark" viewBox="0 0 24 24" aria-hidden="true"><path d="M3 6h7l4 5h7M3 12h5l4 5h9M3 18h4"/></svg>LiteLLM</div>${groups.map(([title, items]) => `<div class="nav-group"><div class="eyebrow">${title}</div>${items.map(([glyph, label, active]) => `<div class="nav-item ${active ? "active" : ""}">${icon(glyph)}${label}</div>`).join("")}</div>`).join("")}<div class="nav-footer"><div class="avatar">AD</div><div><strong class="small">Demo workspace</strong><p class="muted small">Proxy Admin</p></div></div></aside>`;
}

function layerPanel() {
  return `<aside class="panel layer-panel" aria-label="Policy layers"><h3>Policy layers</h3><button class="layer ${scope === "global" ? "selected" : ""}" data-scope="global" aria-pressed="${scope === "global"}">${icon("globe")}Global Base${scope === "global" ? `<span class="check">${icon("check")}</span>` : ""}</button><div class="team-tree">${teams.map((team) => `<button class="layer ${scope === team.id ? "selected" : ""}" data-scope="${team.id}" aria-pressed="${scope === team.id}">${icon("users")}${team.name}${scope === team.id ? `<span class="check">${icon("check")}</span>` : ""}</button>`).join("")}</div><div class="layer-note"><strong>One baseline. Team-specific settings.</strong><p>Teams inherit global settings. Locked keys stay fixed, and lists combine without duplicates.</p></div></aside>`;
}

function removeButton(kind, key, label) {
  return `<button class="icon-button" type="button" data-remove="${kind}" data-key="${escape(key)}" aria-label="Remove ${escape(label)}">${icon("x")}</button>`;
}

function chipsField({ label, name, entries, placeholder, help, locked }) {
  return `<div class="field"><label for="${name}-input">${label}</label><div><div class="chips">${entries.map((entry, index) => `<span class="chip"><code>${escape(entry)}</code>${locked ? icon("lock") : removeButton(name, index, entry)}</span>`).join("") || '<span class="muted small">None added</span>'}</div>${locked ? `<p class="field-help">Locked by Global Base</p>` : `<form class="inline-form" data-form="${name}"><input id="${name}-input" name="value" placeholder="${placeholder}" required maxlength="240" autocomplete="off"/><button class="button" type="submit">${icon("plus")}Add</button></form>`}${help ? `<p class="field-help">${help}</p>` : ""}</div></div>`;
}

function inheritedPanel() {
  if (scope === "global")
    return `<div class="info-note">These settings apply to every team. Lock individual keys below to prevent team overrides. The JSON editor supports any Claude Code setting.</div>`;
  const global = draft.global.claude_code;
  return `<section class="section"><div class="section-title"><h3>Inherited from Global Base</h3><p>Teams can add settings without changing these inherited rules.</p></div><div class="inherited"><div class="inherited-row"><span>Permission bypass <strong>${global.permissions?.disableBypassPermissionsMode === "disable" ? "disabled" : "not disabled"}</strong></span>${source(isLocked("claude_code.permissions.disableBypassPermissionsMode"))}</div><div class="inherited-row"><span>Denied tools <code>${escape((global.permissions?.deny || []).join(", ") || "None")}</code></span>${source(isLocked("claude_code.permissions.deny"))}</div><div class="inherited-row"><span>Gateway <code>${escape(global.env?.ANTHROPIC_BASE_URL || "Not set")}</code></span>${source(isLocked("claude_code.env.ANTHROPIC_BASE_URL"))}</div></div></section>`;
}

function settingsEditor() {
  const settings = settingsForEditor(draft, scope);
  const effective = resolved();
  const modes = ["default", "plan", "acceptEdits", "dontAsk", "bypassPermissions"];
  const selectedMode = settings.permissions?.defaultMode || effective.settings.permissions?.defaultMode || "default";
  if (!modes.includes(selectedMode)) modes.push(selectedMode);
  return `<div class="workspace">${layerPanel()}<div class="panel"><header class="scope-head"><div><h2>${icon(scope === "global" ? "globe" : "users")}${scopeName()}</h2><p class="muted small" style="margin-top:6px">${scope === "global" ? "Applies to all teams" : `${teams.find((team) => team.id === scope).members} members · Inherits Global Base`}</p></div><span class="status ${isDirty() ? "draft" : ""}"><i></i>${isDirty() ? "Unpublished changes" : `Published · v${version}`}</span></header>${inheritedPanel()}<section class="section"><div class="section-title"><h3>${scope === "global" ? "Global configuration" : "Team configuration"}</h3></div><div class="field"><label for="default-mode">Default permission mode<small>permissions.defaultMode</small></label><div><select id="default-mode" ${isLocked("claude_code.permissions.defaultMode") ? "disabled" : ""}>${modes.map((mode) => `<option ${mode === selectedMode ? "selected" : ""}>${escape(mode)}</option>`).join("")}</select>${defaultModeHelp()}</div></div>${scope === "global" ? `<div class="field"><span class="field-label">Disable bypass mode</span><div class="row"><input type="checkbox" id="bypass" ${settings.permissions?.disableBypassPermissionsMode === "disable" ? "checked" : ""}/><label for="bypass">Block permission bypass</label></div></div><div class="field"><span></span>${lockControl("claude_code.permissions.disableBypassPermissionsMode", "Lock bypass setting")}</div>` : ""}${denyField(settings)}${mcpField(settings)}</section>${pluginsSection(settings)}${environmentSection(settings)}${advancedSection(settings)}<footer class="workspace-footer"><span class="row">${icon("info")}Claude Code first · Design under exploration</span><span>Browser-only prototype</span></footer></div></div>`;
}

function defaultModeHelp() {
  if (scope === "global") return lockControl("claude_code.permissions.defaultMode", "Lock default mode");
  if (isLocked("claude_code.permissions.defaultMode"))
    return '<p class="field-help">Locked by Global Base. Any team override is ignored.</p>';
  return "";
}

function pluginsSection(settings) {
  const plugins = Object.entries(settings.enabledPlugins || {});
  return `<section class="section"><div class="section-title"><h3>Plugins & marketplaces</h3><p>Give this team the tools they need in Claude Code.</p></div><div class="field"><span class="field-label">Enabled plugins<small>enabledPlugins</small></span><div>${plugins.map(([name, enabled]) => `<div class="plugin"><label><input type="checkbox" data-plugin="${escape(name)}" ${enabled ? "checked" : ""} ${isLocked(`claude_code.enabledPlugins.${name}`) ? "disabled" : ""}/><code>${escape(name)}</code></label>${isLocked(`claude_code.enabledPlugins.${name}`) ? icon("lock") : removeButton("plugin", name, name)}</div>`).join("") || '<p class="muted small">No team plugins configured</p>'}${isLocked("claude_code.enabledPlugins") ? "" : '<form class="inline-form" data-form="plugin"><input name="value" aria-label="Plugin identifier" placeholder="plugin-name@marketplace" required maxlength="150"/><button class="button" type="submit">Add plugin</button></form>'}<p class="field-help">${Object.keys(settings.extraKnownMarketplaces || {}).length} marketplace configured. Edit sources in Advanced JSON.</p></div></div></section>`;
}

function environmentSection(settings) {
  const env = Object.entries(settings.env || {});
  return `<section class="section"><div class="section-title"><h3>Environment</h3><p>Client configuration only. This does not remove variables from a developer’s shell.</p></div><div class="field"><span class="field-label">Environment variables<small>env</small></span><div>${env.map(([key, value]) => `<div class="env-row"><div><code>${escape(key)}</code><code class="muted">${escape(value)}</code></div>${scope !== "global" && isLocked(`claude_code.env.${key}`) ? source() : removeButton("env", key, key)}</div>`).join("") || '<p class="muted small">No team environment variables</p>'}${isLocked("claude_code.env") ? "" : '<form class="env-form" data-form="env"><input name="key" aria-label="Variable name" placeholder="VARIABLE_NAME" required pattern="[A-Za-z_][A-Za-z0-9_]*"/><input name="value" aria-label="Variable value" placeholder="Value"/><button class="button" type="submit">Add</button></form>'}<p class="field-help">Use demo values only. Nothing is sent to a server.</p></div></div></section>`;
}

function advancedSection(settings) {
  return `<details class="section" id="advanced"><summary>${icon("code")}Advanced JSON<span class="muted">Hooks, marketplaces, and any native setting</span>${icon("arrow")}</summary><p class="muted small" style="margin-bottom:12px">Edit this layer’s generic claude_code block and dot-path locked_keys. Unknown keys are preserved.</p><form data-form="json"><label for="json-editor" class="sr-only">Layer JSON</label><textarea id="json-editor" class="json-editor" name="value" spellcheck="false">${escape(stableText(draft[scope]))}</textarea><p id="json-error" class="error" role="alert"></p><div class="row between" style="margin-top:10px"><span class="muted small">Changes stay in your draft until published.</span><button class="button" type="submit">Apply to draft</button></div></form></details>${scope === "global" ? `<details class="section"><summary>${icon("lock")}Locked keys<span class="muted">${draft.global.locked_keys.length} keys</span>${icon("arrow")}</summary>${draft.global.locked_keys.map((key) => `<div class="env-row"><code>${escape(key)}</code>${removeButton("lock", key, key)}</div>`).join("")}<form class="inline-form" data-form="lock"><input name="value" aria-label="Dot-path to lock" placeholder="claude_code.env.OTEL_SERVICE_NAME" required/><button class="button" type="submit">Lock key</button></form></details>` : ""}`;
}

function denyField(settings) {
  const config = {
    label: "Deny rules",
    name: "deny",
    entries: settings.permissions?.deny || [],
    placeholder: "Edit(migrations/**)",
    help:
      scope === "global"
        ? "Inherited deny rules cannot be removed by teams."
        : "Added to the inherited global deny rules.",
    locked: isLocked("claude_code.permissions.deny"),
  };
  return chipsField(config);
}

function mcpField(settings) {
  const config = {
    label: "Allowed MCP servers",
    name: "mcp",
    entries: (settings.allowedMcpServers || []).map((entry) => entry.serverName || JSON.stringify(entry)),
    placeholder: "e.g. staging-docs",
    help: "This prototype edits server-name entries. Other native settings are available in JSON.",
    locked: isLocked("claude_code.allowedMcpServers"),
  };
  return chipsField(config);
}

function lockControl(path, label) {
  return `<label class="row muted small" style="margin-top:8px"><input type="checkbox" data-lock="${path}" ${draft.global.locked_keys.includes(path) ? "checked" : ""}/>${label}</label>`;
}

function scopeTools() {
  return `<div class="scope-tools"><label for="inspect-team" class="sr-only">Inspect policy for</label><select id="inspect-team"><option value="global" ${scope === "global" ? "selected" : ""}>Global Base</option>${teams.map((team) => `<option value="${team.id}" ${scope === team.id ? "selected" : ""}>${team.name}</option>`).join("")}</select><span class="status ${isDirty() ? "draft" : ""}"><i></i>${isDirty() && tab !== "demo" ? "Draft preview" : `Published · v${version}`}</span></div>`;
}

function effectivePolicy() {
  const effective = resolved();
  const payload = { uuid: currentEtag, checksum: currentEtag, settings: effective.settings };
  return `${scopeTools()}${isDirty() ? '<div class="info-note">Previewing unpublished settings. The developer demo uses only the last published version.</div>' : ""}<div class="effective-grid"><section class="panel"><div class="code-head"><div class="row">${icon("file")}<strong class="small">managed_settings.json</strong></div>${button(copied ? "Copied" : "Copy JSON", "copy", "copy", "quiet")}</div><div class="response"><span class="green">GET</span> /claude_code_gateway/managed/settings <span class="green">200 OK · simulated response</span><br/>ETag <span data-etag>${escape(currentEtag || "Computing…")}</span></div><pre class="json-output" id="json-output">${escape(stableText(payload))}</pre><footer class="workspace-footer"><span>${refreshed ? "304 Not Modified · ETag unchanged" : "Conditional requests supported in the simulation"}</span>${button("Simulate refresh", "refresh", "refresh", "quiet")}</footer></section><aside class="panel provenance"><h3 style="margin-bottom:7px">Where each setting comes from</h3><p class="small muted" style="margin-bottom:16px">Objects merge. Lists combine. Child scalars override unless locked by a parent.</p>${[...effective.provenance].map(([path, name]) => `<div class="provenance-row"><code>${escape(path.replace(/^claude_code\./, ""))}</code><div class="row between"><span>${escape(name)}${Array.isArray(path.split(".").reduce((obj, key) => obj?.[key], { claude_code: effective.settings })) && scope !== "global" && name !== "Global Base" ? " · lists combined" : ""}</span>${[...effective.locks].some(([lock]) => path === lock || path.startsWith(`${lock}.`)) ? `<span class="source">${icon("lock")} Locked</span>` : ""}</div></div>`).join("")}${effective.conflicts.length ? `<div class="error">${effective.conflicts.length} locked override(s) ignored. Parent values are retained.</div>` : ""}</aside></div>`;
}

function developerDemo() {
  return `${scopeTools()}<div class="simulation-note">${icon("info")}Simulated Claude Code session. No CLI process runs, and no client policy is enforced.</div>${isDirty() ? '<div class="info-note">Your draft is not published. This session still uses the last published settings.</div>' : ""}<div class="terminal-wrap"><div class="terminal"><div class="terminal-bar"><div class="traffic"><i></i><i></i><i></i></div><span>/work/demo-app · Claude Code simulation</span><span>v${version}</span></div><div class="terminal-body"><pre><span class="dim"># Published policy for ${escape(scopeName())}</span>\n<span class="success">❯</span> <span class="command">claude</span>\n<span class="highlight">LiteLLM</span>  Managed settings loaded from gateway.example.com\n<span class="dim">GET /claude_code_gateway/managed/settings</span>  <span class="success">200 OK (simulated)</span>\n<span class="dim">Layers  Global Base${scope !== "global" ? ` / ${escape(scopeName())}` : ""}</span>\n</pre><div id="terminal-log" aria-live="polite">${terminalEntries.join("")}</div><pre style="margin-top:22px"><span class="success">❯</span> <span class="dim">Choose a scenario below</span></pre></div></div><div class="scenario-bar">${button("Inspect permissions", "scenario-permissions", "shield")}${button("Try bypass mode", "scenario-bypass", "lock")}${button("Try a file edit", "scenario-edit", "file")}${button("List plugins & MCP", "scenario-tools", "box")}${button("Hourly refresh", "scenario-poll", "refresh")}</div><div class="terminal-controls"><span>Simulation uses published settings, never your draft.</span>${button("Clear terminal", "clear", "refresh", "quiet")}</div></div>`;
}

function render() {
  const views = { settings: settingsEditor, effective: effectivePolicy, demo: developerDemo };
  app.innerHTML = `${sidebar()}<main class="main"><header class="topbar"><div class="breadcrumbs">AI Gateway ${icon("arrow")}<strong>Agent policies</strong></div><span class="prototype">${icon("info")}Exploratory prototype · Browser only</span></header><div class="content"><div class="page-heading"><div><h1>Agent policies</h1><p class="muted">Manage Claude Code settings across teams, with a shared global baseline.</p></div><div class="actions">${button("Reset demo", "reset", "refresh")}${button("Publish changes", "publish", "", "primary")}</div></div><nav class="tabs" role="tablist" aria-label="Policy views">${[
    ["settings", "Settings"],
    ["effective", "Effective policy"],
    ["demo", "Developer demo"],
  ]
    .map(
      ([value, label]) =>
        `<button class="tab" role="tab" aria-selected="${tab === value}" data-tab="${value}" id="tab-${value}" aria-controls="view">${label}</button>`,
    )
    .join("")}</nav><div id="view" role="tabpanel" aria-labelledby="tab-${tab}">${views[tab]()}</div></div></main>`;
  document.querySelector('[data-action="publish"]').disabled = !isDirty();
  updateEtag();
}

async function updateEtag() {
  const request = ++etagRequest;
  const digest = await etagFor(resolved().settings);
  if (request !== etagRequest) return;
  currentEtag = digest;
  document.querySelectorAll("[data-etag]").forEach((node) => {
    node.textContent = digest;
  });
  const output = document.querySelector("#json-output");
  if (output) output.textContent = stableText({ uuid: digest, checksum: digest, settings: resolved().settings });
}

function mutate(edit) {
  const next = structuredClone(draft);
  edit(next[scope]);
  validatePolicy(next[scope]);
  draft = next;
  refreshed = false;
  render();
}

function showPublishDialog() {
  const changed = changedScopes();
  const conflicts = teams.flatMap((team) => resolveLayers(layersFor(draft, team.id)).conflicts);
  dialog.innerHTML = `<div class="dialog-body"><h2 id="publish-title">Publish policy changes?</h2><p>Update the demo’s published settings. Global changes apply to all three demo teams.</p><div class="dialog-summary">${changed.map((key) => `<code>${icon(key === "global" ? "globe" : "users")} ${escape(key === "global" ? "Global Base" : teams.find((team) => team.id === key).name)}</code>`).join("")}</div>${conflicts.length ? `<p class="error">${conflicts.length} inherited lock conflict(s) will be ignored. Global values stay in the effective policy.</p>` : ""}<p>This saves in this browser tab only. It does not change your LiteLLM deployment.</p><p id="publish-error" class="error" role="alert"></p></div><div class="dialog-actions">${button("Cancel", "cancel")}${button(`Publish v${version + 1}`, "confirm-publish", "", "primary")}</div>`;
  dialog.showModal();
}

function addScenario(kind) {
  const effective = resolved(published);
  const settings = effective.settings;
  let command, output;
  if (kind === "permissions") {
    command = "/permissions";
    output = `<span class="highlight">Mode  ${escape(settings.permissions?.defaultMode || "default")}</span>\n${(settings.permissions?.deny || []).map((rule) => `Deny  ${escape(rule)}`).join("\n") || "No deny rules"}`;
  } else if (kind === "bypass") {
    command = "claude --dangerously-skip-permissions";
    const denied = settings.permissions?.disableBypassPermissionsMode === "disable";
    output = denied
      ? '<span class="fail">Denied (simulated)</span>  Permission bypass is disabled.\n<span class="dim">Source  Global Base / permissions.disableBypassPermissionsMode</span>'
      : '<span class="success">Bypass is not disabled by this policy.</span>\n<span class="dim">Actual behavior depends on the installed Claude Code client.</span>';
  } else if (kind === "edit") {
    const rules = settings.permissions?.deny || [];
    const rule = rules.find((entry) => /^Edit\(.+\)$/.test(entry));
    const path = rule
      ? rule.slice(5, -1).replace(/\*\*/g, "example.ts").replace(/\*/g, "example")
      : "ui/HelpBanner.tsx";
    command = `Edit ${path}`;
    output = rule
      ? `<span class="fail">Denied (simulated)</span>  ${escape(path)}\n<span class="dim">Matched  ${escape(rule)}</span>`
      : '<span class="highlight">No matching edit deny rule in this example.</span>\n<span class="dim">This is not an authorization check. Other Claude Code rules still apply.</span>';
  } else if (kind === "tools") {
    command = "/plugins and /mcp";
    output = `Enabled plugins  ${escape(
      Object.entries(settings.enabledPlugins || {})
        .filter(([, enabled]) => enabled)
        .map(([name]) => name)
        .join(", ") || "None",
    )}\nMCP allowlist    ${escape((settings.allowedMcpServers || []).map((entry) => entry.serverName || JSON.stringify(entry)).join(", ") || "Not configured")}`;
  } else {
    command = "# Hourly managed settings refresh";
    output =
      '<span class="dim">If-None-Match matches the published settings</span>\n<span class="success">304 Not Modified (simulated)</span>';
  }
  terminalEntries.push(
    `<pre class="entry" style="margin-top:22px"><span class="success">❯</span> <span class="command">${escape(command)}</span>\n${output}</pre>`,
  );
  render();
}

document.addEventListener("click", async (event) => {
  const target = event.target.closest("button");
  if (!target) return;
  if (target.dataset.tab) {
    tab = target.dataset.tab;
    render();
    return;
  }
  if (target.dataset.scope) {
    scope = target.dataset.scope;
    terminalEntries = [];
    render();
    return;
  }
  if (target.dataset.remove) {
    const key = target.dataset.key;
    const kind = target.dataset.remove;
    mutate((policy) => {
      if (kind === "deny") policy.claude_code.permissions.deny.splice(Number(key), 1);
      if (kind === "mcp") policy.claude_code.allowedMcpServers.splice(Number(key), 1);
      if (kind === "plugin") delete policy.claude_code.enabledPlugins[key];
      if (kind === "env") delete policy.claude_code.env[key];
      if (kind === "lock") policy.locked_keys = policy.locked_keys.filter((path) => path !== key);
    });
    return;
  }
  const action = target.dataset.action;
  if (action?.startsWith("scenario-")) {
    addScenario(action.slice(9));
    return;
  }
  if (action === "publish") showPublishDialog();
  if (action === "cancel") dialog.close();
  if (action === "confirm-publish") {
    const nextVersion = version + 1;
    try {
      sessionStorage.setItem("agent-policy-prototype", JSON.stringify({ policies: draft, version: nextVersion }));
    } catch {
      document.querySelector("#publish-error").textContent =
        "Browser storage is unavailable. Allow session storage and retry.";
      return;
    }
    published = structuredClone(draft);
    version = nextVersion;
    terminalEntries = [];
    dialog.close();
    render();
    notify(`Published v${version} in this demo. No server settings changed.`);
  }
  if (action === "copy") {
    try {
      await navigator.clipboard.writeText(
        stableText({ uuid: currentEtag, checksum: currentEtag, settings: resolved().settings }),
      );
      copied = true;
      render();
      notify("Effective JSON copied");
    } catch {
      notify("Clipboard unavailable. Select and copy the JSON directly.");
    }
  }
  if (action === "refresh") {
    refreshed = true;
    render();
    notify("Simulated 304 Not Modified. The effective settings are unchanged.");
  }
  if (action === "clear") {
    terminalEntries = [];
    render();
  }
  if (action === "reset") {
    draft = initialPolicies();
    published = structuredClone(draft);
    version = 1;
    terminalEntries = [];
    refreshed = false;
    try {
      sessionStorage.removeItem("agent-policy-prototype");
    } catch {}
    render();
    notify("Demo reset to its starting settings");
  }
});

document.addEventListener("change", (event) => {
  const input = event.target;
  if (input.id === "inspect-team") {
    scope = input.value;
    terminalEntries = [];
    render();
  }
  if (input.id === "default-mode")
    mutate((policy) => {
      (policy.claude_code.permissions ||= {}).defaultMode = input.value;
    });
  if (input.id === "bypass")
    mutate((policy) => {
      (policy.claude_code.permissions ||= {}).disableBypassPermissionsMode = input.checked ? "disable" : "enable";
    });
  if (input.dataset.plugin)
    mutate((policy) => {
      policy.claude_code.enabledPlugins[input.dataset.plugin] = input.checked;
    });
  if (input.dataset.lock)
    mutate((policy) => {
      if (input.checked && input.dataset.lock === "claude_code.permissions.defaultMode") {
        (policy.claude_code.permissions ||= {}).defaultMode ||= "default";
      }
      policy.locked_keys = input.checked
        ? [...new Set([...policy.locked_keys, input.dataset.lock])]
        : policy.locked_keys.filter((key) => key !== input.dataset.lock);
    });
});

document.addEventListener("submit", (event) => {
  const form = event.target;
  if (!form.dataset.form) return;
  event.preventDefault();
  const data = new FormData(form);
  const value = String(data.get("value") || "").trim();
  const kind = form.dataset.form;
  try {
    if (kind === "json") {
      const next = validatePolicy(JSON.parse(value));
      const copy = structuredClone(draft);
      copy[scope] = next;
      draft = copy;
      render();
      document.querySelector("#advanced").open = true;
      const conflicts = resolved().conflicts;
      notify(
        conflicts.length
          ? "Draft updated. Locked parent values remain in the effective policy."
          : "JSON applied to draft",
      );
      return;
    }
    if (!value && kind !== "env") return;
    mutate((policy) => {
      const settings = policy.claude_code;
      if (kind === "deny") {
        const permissions = (settings.permissions ||= {});
        permissions.deny = [...new Set([...(permissions.deny || []), value])];
      }
      if (kind === "mcp") {
        const servers = (settings.allowedMcpServers ||= []);
        if (!servers.some((entry) => entry.serverName === value)) servers.push({ serverName: value });
      }
      if (kind === "plugin") (settings.enabledPlugins ||= {})[value] = true;
      if (kind === "env") (settings.env ||= {})[String(data.get("key")).trim()] = String(data.get("value"));
      if (kind === "lock") policy.locked_keys = [...new Set([...policy.locked_keys, value])];
    });
  } catch (error) {
    if (kind === "json") document.querySelector("#json-error").textContent = error.message;
    else notify(error.message);
  }
});

window.addEventListener("beforeunload", (event) => {
  if (isDirty()) {
    event.preventDefault();
    event.returnValue = "";
  }
});
render();
