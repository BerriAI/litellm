import assert from "node:assert/strict";
import { test } from "node:test";
import {
  etagFor,
  initialPolicies,
  layersFor,
  resolveLayers,
  validatePolicy,
  settingsForEditor,
} from "../public/prototypes/agent-policies/model.mjs";

test("A team can add permissions and MCP servers without changing the global baseline", () => {
  const policies = initialPolicies();
  const original = structuredClone(policies);
  const result = resolveLayers(layersFor(policies, "support"));
  assert.deepEqual(result.settings.permissions.deny, ["Read(./.env)", "Bash(curl:*)", "Edit(api/**)", "Write(api/**)"]);
  assert.equal(result.settings.permissions.defaultMode, "plan");
  assert.equal(result.settings.env.ANTHROPIC_BASE_URL, policies.global.claude_code.env.ANTHROPIC_BASE_URL);
  assert.deepEqual(result.settings.allowedMcpServers, policies.support.claude_code.allowedMcpServers);
  assert.deepEqual(policies, original);
});

test("Locked scalar values survive team overrides and report the conflicting source", () => {
  const policies = initialPolicies();
  policies.support.claude_code.permissions.disableBypassPermissionsMode = "enable";
  policies.support.claude_code.env.ANTHROPIC_BASE_URL = "https://another.example.com";
  const result = resolveLayers(layersFor(policies, "support"));
  assert.equal(result.settings.permissions.disableBypassPermissionsMode, "disable");
  assert.equal(result.settings.env.ANTHROPIC_BASE_URL, policies.global.claude_code.env.ANTHROPIC_BASE_URL);
  assert.deepEqual(
    result.conflicts.map(({ path }) => path),
    ["claude_code.permissions.disableBypassPermissionsMode", "claude_code.env.ANTHROPIC_BASE_URL"],
  );
  assert.equal(result.provenance.get("claude_code.permissions.disableBypassPermissionsMode"), "Global Base");
});

test("A parent-object lock also protects future nested settings", () => {
  const policies = initialPolicies();
  policies.global.locked_keys.push("claude_code.permissions");
  const result = resolveLayers(layersFor(policies, "support"));
  assert.deepEqual(result.settings.permissions, policies.global.claude_code.permissions);
  assert.ok(result.conflicts.some(({ path }) => path === "claude_code.permissions"));
});

test("Locked arrays remain exact while unlocked arrays combine and deduplicate structurally", () => {
  const global = {
    claude_code: { future: { list: [{ a: 1, b: 2 }], pinned: ["one"] } },
    locked_keys: ["claude_code.future.pinned"],
  };
  const team = { claude_code: { future: { list: [{ b: 2, a: 1 }, { a: 3 }], pinned: ["two"] } }, locked_keys: [] };
  const result = resolveLayers([
    { name: "Global Base", policy: global },
    { name: "Demo Team", policy: team },
  ]);
  assert.deepEqual(result.settings.future.list, [{ a: 1, b: 2 }, { a: 3 }]);
  assert.deepEqual(result.settings.future.pinned, ["one"]);
});

test("Unknown settings, hooks, marketplaces, and plugins survive without a field whitelist", () => {
  const policies = initialPolicies();
  policies.support.claude_code.futureFeature = { active: true, nested: { count: 3 } };
  policies.support.claude_code.allowedMcpServers.push({ serverCommand: ["demo", "serve"] });
  const result = resolveLayers(layersFor(policies, "support"));
  for (const key of ["futureFeature", "hooks", "extraKnownMarketplaces", "enabledPlugins", "allowedMcpServers"]) {
    assert.deepEqual(result.settings[key], policies.support.claude_code[key]);
  }
});

test("Team policies stay isolated and a third layer inherits locks", () => {
  const policies = initialPolicies();
  const support = resolveLayers(layersFor(policies, "support"));
  const engineering = resolveLayers(layersFor(policies, "engineering"));
  assert.equal(support.settings.permissions.defaultMode, "plan");
  assert.equal(engineering.settings.permissions.defaultMode, "default");
  const result = resolveLayers([
    ...layersFor(policies, "support"),
    {
      name: "Future layer",
      policy: { claude_code: { env: { ANTHROPIC_BASE_URL: "https://other.example.com" } }, locked_keys: [] },
    },
  ]);
  assert.equal(result.settings.env.ANTHROPIC_BASE_URL, policies.global.claude_code.env.ANTHROPIC_BASE_URL);
});

test("Invalid editor input fails clearly and cannot pollute object prototypes", () => {
  assert.throws(() => validatePolicy({ claude_code: {}, locked_keys: ["bad.path"] }), /Lock paths/);
  assert.throws(
    () => validatePolicy({ claude_code: { permissions: { deny: "invalid" } }, locked_keys: [] }),
    /list of strings/,
  );
  const polluted = JSON.parse('{"claude_code":{"__proto__":{"polluted":true}},"locked_keys":[]}');
  assert.throws(() => validatePolicy(polluted), /Unsupported property/);
  assert.equal({}.polluted, undefined);
});

test("The simulated ETag changes with effective settings, not JSON property order", async () => {
  const first = await etagFor({ env: { A: "one", B: "two" }, permissions: { defaultMode: "plan" } });
  const reordered = await etagFor({ permissions: { defaultMode: "plan" }, env: { B: "two", A: "one" } });
  const changed = await etagFor({ env: { A: "changed", B: "two" }, permissions: { defaultMode: "plan" } });
  assert.equal(first, reordered);
  assert.notEqual(first, changed);
});

test("Locked guided fields display effective values instead of ignored team overrides", () => {
  const policies = initialPolicies();
  policies.global.claude_code.permissions.defaultMode = "default";
  policies.global.locked_keys.push("claude_code.permissions.defaultMode");
  policies.support.claude_code.env.ANTHROPIC_BASE_URL = "https://ignored.example.com";
  const shown = settingsForEditor(policies, "support");
  assert.equal(shown.permissions.defaultMode, "default");
  assert.equal(shown.env.ANTHROPIC_BASE_URL, policies.global.claude_code.env.ANTHROPIC_BASE_URL);
  assert.equal(policies.support.claude_code.permissions.defaultMode, "plan");
});

test("Locking an absent future setting omits team overrides without breaking its ETag", async () => {
  const policies = initialPolicies();
  policies.global.locked_keys.push("claude_code.futureSetting");
  policies.support.claude_code.futureSetting = "ignored";
  const result = resolveLayers(layersFor(policies, "support"));
  const shown = settingsForEditor(policies, "support");
  assert.equal(shown.futureSetting, undefined);
  assert.equal(JSON.parse(JSON.stringify(result.settings)).futureSetting, undefined);
  assert.equal(await etagFor(result.settings), await etagFor(JSON.parse(JSON.stringify(result.settings))));
});
