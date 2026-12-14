export const teams = [
  { id: "support", name: "Customer Support", description: "UI and documentation changes", members: 24 },
  { id: "engineering", name: "Engineering", description: "Application development", members: 68 },
  { id: "operations", name: "Operations", description: "Internal tools and runbooks", members: 12 },
];

export function initialPolicies() {
  return {
    global: {
      claude_code: {
        permissions: { disableBypassPermissionsMode: "disable", deny: ["Read(./.env)", "Bash(curl:*)"] },
        env: { ANTHROPIC_BASE_URL: "https://gateway.example.com", OTEL_SERVICE_NAME: "coding-agents" },
      },
      locked_keys: ["claude_code.permissions.disableBypassPermissionsMode", "claude_code.env.ANTHROPIC_BASE_URL"],
    },
    support: {
      claude_code: {
        permissions: { defaultMode: "plan", deny: ["Edit(api/**)", "Write(api/**)"] },
        allowedMcpServers: [{ serverName: "docs" }, { serverName: "helpdesk" }],
        enabledPlugins: { "support-tools@company": true },
        extraKnownMarketplaces: { company: { source: { source: "github", repo: "example/agent-plugins" } } },
        hooks: { PreToolUse: [{ matcher: "Edit|Write", hooks: [{ type: "command", command: "audit-ui-edit" }] }] },
        env: { TEAM_REGION: "us-west" },
      },
      locked_keys: [],
    },
    engineering: {
      claude_code: {
        permissions: { defaultMode: "default", deny: ["Bash(git push --force:*)"] },
        allowedMcpServers: [{ serverName: "docs" }, { serverName: "staging" }],
        enabledPlugins: { "review-tools@company": true },
        env: { TEAM_REGION: "eu-west" },
      },
      locked_keys: [],
    },
    operations: {
      claude_code: { permissions: { defaultMode: "plan", deny: [] }, allowedMcpServers: [{ serverName: "docs" }] },
      locked_keys: [],
    },
  };
}

const object = (value) => value !== null && typeof value === "object" && !Array.isArray(value);
const related = (parent, child) => parent === child || child.startsWith(`${parent}.`);
function canonical(value) {
  if (object(value))
    return JSON.stringify(
      Object.fromEntries(
        Object.keys(value)
          .filter((key) => value[key] !== undefined)
          .sort()
          .map((key) => [key, JSON.parse(canonical(value[key]))]),
      ),
    );
  if (Array.isArray(value)) return JSON.stringify(value.map((item) => JSON.parse(canonical(item))));
  return JSON.stringify(value);
}

export function validatePolicy(policy) {
  if (!object(policy) || !object(policy.claude_code) || !Array.isArray(policy.locked_keys)) {
    throw new Error("Use an object with a claude_code object and a locked_keys array.");
  }
  const visit = (value) => {
    if (Array.isArray(value)) return value.forEach(visit);
    if (!object(value)) return;
    for (const [key, entry] of Object.entries(value)) {
      if (["__proto__", "constructor", "prototype"].includes(key)) throw new Error(`Unsupported property ${key}.`);
      visit(entry);
    }
  };
  visit(policy);
  if (
    policy.locked_keys.some(
      (path) => typeof path !== "string" || !path.startsWith("claude_code.") || path.split(".").some((part) => !part),
    )
  ) {
    throw new Error("Lock paths must start with claude_code. and name a setting.");
  }
  const settings = policy.claude_code;
  if (settings.permissions !== undefined && !object(settings.permissions))
    throw new Error("permissions must be an object.");
  if (
    settings.permissions?.deny !== undefined &&
    (!Array.isArray(settings.permissions.deny) || settings.permissions.deny.some((entry) => typeof entry !== "string"))
  )
    throw new Error("permissions.deny must be a list of strings.");
  if (
    settings.allowedMcpServers !== undefined &&
    (!Array.isArray(settings.allowedMcpServers) || settings.allowedMcpServers.some((entry) => !object(entry)))
  )
    throw new Error("MCP servers must be a list of objects.");
  if (
    settings.env !== undefined &&
    (!object(settings.env) || Object.values(settings.env).some((value) => typeof value !== "string"))
  )
    throw new Error("Environment values must be strings.");
  if (
    settings.enabledPlugins !== undefined &&
    (!object(settings.enabledPlugins) ||
      Object.values(settings.enabledPlugins).some((value) => typeof value !== "boolean"))
  )
    throw new Error("Plugin values must be true or false.");
  return policy;
}

export function resolveLayers(layers) {
  let result = {};
  const locks = new Map();
  const provenance = new Map();
  const conflicts = [];
  for (const { name, policy } of layers) {
    validatePolicy(policy);
    function merge(parent, child, path) {
      const lock = [...locks.keys()].find((key) => related(key, path));
      if (lock) {
        if (canonical(parent) !== canonical(child)) conflicts.push({ path, source: locks.get(lock) });
        return parent;
      }
      if (object(child) && (parent === undefined || object(parent))) {
        const next = { ...parent };
        for (const [key, value] of Object.entries(child))
          next[key] = merge(next[key], value, path ? `${path}.${key}` : key);
        return next;
      }
      if ([...locks.keys()].some((key) => related(path, key))) {
        conflicts.push({ path, source: "Global Base" });
        return parent;
      }
      provenance.set(path, name);
      if (Array.isArray(parent) && Array.isArray(child)) {
        const union = new Map(parent.map((entry) => [canonical(entry), entry]));
        child.forEach((entry) => union.set(canonical(entry), entry));
        return [...union.values()];
      }
      return structuredClone(child);
    }
    result = merge(result, { claude_code: policy.claude_code }, "");
    policy.locked_keys.forEach((path) => {
      if (!locks.has(path)) locks.set(path, name);
    });
  }
  return { settings: result.claude_code, locks, provenance, conflicts };
}

export function layersFor(policies, scope) {
  return [
    { name: "Global Base", policy: policies.global },
    ...(scope === "global" ? [] : [{ name: teams.find((team) => team.id === scope).name, policy: policies[scope] }]),
  ];
}

export function stableText(value) {
  return JSON.stringify(value, null, 2);
}

export function settingsForEditor(policies, scope) {
  const settings = structuredClone(policies[scope].claude_code);
  if (scope === "global") return settings;
  const effective = resolveLayers(layersFor(policies, scope)).settings;
  for (const path of policies.global.locked_keys) {
    const keys = path.split(".").slice(1);
    const key = keys.pop();
    const parent = keys.reduce((entry, part) => entry?.[part], settings);
    if (!object(parent) || !Object.hasOwn(parent, key)) continue;
    const value = [...keys, key].reduce((entry, part) => entry?.[part], effective);
    if (value === undefined) delete parent[key];
    else parent[key] = structuredClone(value);
  }
  return settings;
}

export async function etagFor(settings) {
  const bytes = new TextEncoder().encode(canonical(settings));
  const digest = await crypto.subtle.digest("SHA-256", bytes);
  return `sha256:${Array.from(new Uint8Array(digest), (byte) => byte.toString(16).padStart(2, "0")).join("")}`;
}
