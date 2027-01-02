import { describe, expect, it } from "vitest";

import {
  applyGuidedClaudeControls,
  buildProvenanceRows,
  extractGuidedClaudeControls,
  GUIDED_LOCK_PATHS,
  parseHarnessJsonInput,
  parseLineList,
  setHarnessSection,
  toggleLockedPath,
} from "./agentPolicyHelpers";

describe("agentPolicyHelpers", () => {
  it("extracts and applies guided Claude Code governance controls while preserving unknown keys", () => {
    const initial = {
      claude_code: {
        extraKnownMarketplaces: { internal: { source: "github", repo: "acme/plugins" } },
        hooks: { PreToolUse: [{ matcher: "Bash", hooks: [] }] },
      },
      codex: { approval_policy: "on-request" },
    };

    const fullPatch = {
      blockLocalMcps: true,
      allowedMcpGatewayServers: ["https://litellm.example.com/mcp/*"],
      disableBypassMode: true,
      allowManagedHooksOnly: true,
      deniedTools: ["Bash(rm -rf:*)", "Edit(migrations/**)"],
      defaultSonnetModel: "claude-sonnet-4-6",
      defaultOpusModel: "claude-opus-4-6",
      enabledPlugins: ["sec-skills@internal"],
    };
    const updated = applyGuidedClaudeControls(initial, fullPatch);

    expect(updated.codex).toEqual({ approval_policy: "on-request" });
    const claude = updated.claude_code as Record<string, unknown>;
    expect(claude.extraKnownMarketplaces).toEqual({ internal: { source: "github", repo: "acme/plugins" } });
    expect(claude.hooks).toEqual({ PreToolUse: [{ matcher: "Bash", hooks: [] }] });
    expect(claude.allowManagedMcpServersOnly).toBe(true);
    expect(claude.deniedMcpServers).toBeUndefined();
    expect(claude.allowedMcpServers).toEqual([{ serverUrl: "https://litellm.example.com/mcp/*" }]);
    expect(claude.allowManagedHooksOnly).toBe(true);
    expect(claude.permissions).toEqual({
      disableBypassPermissionsMode: "disable",
      deny: ["Bash(rm -rf:*)", "Edit(migrations/**)"],
    });
    expect(claude.env).toEqual({
      ANTHROPIC_DEFAULT_SONNET_MODEL: "claude-sonnet-4-6",
      ANTHROPIC_DEFAULT_OPUS_MODEL: "claude-opus-4-6",
    });
    expect(claude.enabledPlugins).toEqual({ "sec-skills@internal": true });

    const extracted = extractGuidedClaudeControls(updated);
    expect(extracted).toEqual(fullPatch);
  });

  it("preserves deny-all allowedMcpServers, serverCommand rules, and disabled plugins on unrelated guided edits", () => {
    const initial = {
      claude_code: {
        allowManagedMcpServersOnly: true,
        allowedMcpServers: [],
        enabledPlugins: { "risky@public": false, "sec-skills@internal": true },
      },
    };
    const patched = applyGuidedClaudeControls(initial, { defaultSonnetModel: "claude-sonnet-4-6" });
    const claude = patched.claude_code as Record<string, unknown>;
    expect(claude.allowedMcpServers).toEqual([]);
    expect(claude.enabledPlugins).toEqual({ "risky@public": false, "sec-skills@internal": true });
    expect(claude.env).toEqual({ ANTHROPIC_DEFAULT_SONNET_MODEL: "claude-sonnet-4-6" });

    const withCommand = {
      claude_code: {
        allowedMcpServers: [{ serverCommand: ["npx", "-y", "internal-mcp"] }],
      },
    };
    const updatedUrls = applyGuidedClaudeControls(withCommand, {
      allowedMcpGatewayServers: ["https://litellm.example.com/mcp/*"],
    });
    const claudeCmd = updatedUrls.claude_code as Record<string, unknown>;
    expect(claudeCmd.allowedMcpServers).toEqual([
      { serverCommand: ["npx", "-y", "internal-mcp"] },
      { serverUrl: "https://litellm.example.com/mcp/*" },
    ]);
  });

  it("clears guided keys cleanly when toggled off", () => {
    const enabledPatch = {
      blockLocalMcps: true,
      allowedMcpGatewayServers: ["https://litellm.example.com/mcp/*"],
      disableBypassMode: true,
      allowManagedHooksOnly: true,
      deniedTools: ["Bash(rm:*)"],
      defaultSonnetModel: "sonnet",
      defaultOpusModel: "",
      enabledPlugins: ["p1"],
    };
    const enabled = applyGuidedClaudeControls({}, enabledPatch);

    const clearedPatch = {
      blockLocalMcps: false,
      allowedMcpGatewayServers: [],
      disableBypassMode: false,
      allowManagedHooksOnly: false,
      deniedTools: [],
      defaultSonnetModel: "",
      defaultOpusModel: "",
      enabledPlugins: [],
    };
    const cleared = applyGuidedClaudeControls(enabled, clearedPatch);

    expect(cleared).toEqual({});
  });

  it("toggles locked paths deterministically", () => {
    const added = toggleLockedPath([], GUIDED_LOCK_PATHS.disableBypassMode, true);
    expect(added).toEqual(["claude_code.permissions.disableBypassPermissionsMode"]);
    const second = toggleLockedPath(added, GUIDED_LOCK_PATHS.mcpManagedOnly, true);
    expect(second).toEqual([
      "claude_code.allowManagedMcpServersOnly",
      "claude_code.permissions.disableBypassPermissionsMode",
    ]);
    const removed = toggleLockedPath(second, GUIDED_LOCK_PATHS.disableBypassMode, false);
    expect(removed).toEqual(["claude_code.allowManagedMcpServersOnly"]);
  });

  it("parses harness JSON input and rejects non-object payloads", () => {
    expect(parseHarnessJsonInput("")).toEqual({ value: {} });
    expect(parseHarnessJsonInput('{"model": "opus"}')).toEqual({ value: { model: "opus" } });
    expect(parseHarnessJsonInput("[1, 2]").error).toContain("JSON object");
    expect(parseHarnessJsonInput("{bad").error).toBeDefined();
  });

  it("updates harness sections without clobbering sibling harnesses", () => {
    const next = setHarnessSection({ claude_code: { a: 1 } }, "codex", { approval_policy: "never" });
    expect(next).toEqual({ claude_code: { a: 1 }, codex: { approval_policy: "never" } });
    const removed = setHarnessSection(next, "codex", {});
    expect(removed).toEqual({ claude_code: { a: 1 } });
  });

  it("parses newline separated lists and formats provenance rows", () => {
    expect(parseLineList(" a \n b \n\n c \n ")).toEqual(["a", "b", "c"]);
    const rows = buildProvenanceRows(
      {
        claude_code: {
          permissions: { disableBypassPermissionsMode: "disable", deny: ["Bash(rm:*)"] },
        },
      },
      {
        "claude_code.permissions.deny": { set_by: "team:payments", locked_by: null },
        "claude_code.permissions.disableBypassPermissionsMode": { set_by: "global", locked_by: "global" },
      },
    );
    const expectedRows = [
      {
        path: "claude_code.permissions.deny",
        valuePreview: '["Bash(rm:*)"]',
        setBy: "team:payments",
        lockedBy: null,
      },
      {
        path: "claude_code.permissions.disableBypassPermissionsMode",
        valuePreview: "disable",
        setBy: "global",
        lockedBy: "global",
      },
    ];
    expect(rows).toEqual(expectedRows);
  });
});
