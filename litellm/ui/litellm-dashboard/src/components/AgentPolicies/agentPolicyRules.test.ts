import { describe, expect, it } from "vitest";

import type { StoredAgentPolicy } from "./agentPolicyApi";
import {
  extractRuleValue,
  formatExceptionLine,
  formatRuleHeadline,
  hasCustomNativeKeys,
  patchRuleValue,
  POLICY_RULES,
  projectRuleSummaries,
} from "./agentPolicyRules";

function makePolicy(
  scopeType: StoredAgentPolicy["scope_type"],
  scopeId: string,
  config: Record<string, unknown>,
  lockedKeys: string[] = [],
): StoredAgentPolicy {
  return {
    policy_id: `${scopeType}-${scopeId || "global"}`,
    scope_type: scopeType,
    scope_id: scopeId,
    config,
    locked_keys: lockedKeys,
    created_at: "2026-12-28T00:00:00Z",
    updated_at: "2026-12-28T00:00:00Z",
  };
}

describe("agentPolicyRules", () => {
  it("projects plain-language rule summaries with scalar and additive exceptions", () => {
    const policies: StoredAgentPolicy[] = [
      makePolicy(
        "global",
        "",
        {
          claude_code: {
            allowManagedMcpServersOnly: true,
            permissions: {
              disableBypassPermissionsMode: "disable",
              deny: ["Bash(rm -rf *)"],
            },
          },
        },
        ["claude_code.permissions.disableBypassPermissionsMode"],
      ),
      makePolicy("team", "team-platform", {
        claude_code: {
          allowManagedMcpServersOnly: false,
          permissions: {
            deny: ["Bash(curl *)"],
          },
        },
      }),
    ];

    const summaries = projectRuleSummaries(policies, [{ team_id: "team-platform", team_alias: "Platform Eng" }]);

    const mcpRule = summaries.find((s) => s.rule.id === "mcpGatewayOnly")!;
    expect(mcpRule.globalValue).toBe(true);
    expect(mcpRule.globalLocked).toBe(false);
    expect(formatRuleHeadline("mcpGatewayOnly", mcpRule.globalValue)).toBe("Only MCP servers on the LiteLLM gateway.");
    expect(mcpRule.exceptions).toHaveLength(1);
    expect(formatExceptionLine(mcpRule.rule, mcpRule.exceptions[0])).toBe(
      "Except Platform Eng allows local MCP servers",
    );

    const bypassRule = summaries.find((s) => s.rule.id === "disableBypassMode")!;
    expect(bypassRule.globalValue).toBe(true);
    expect(bypassRule.globalLocked).toBe(true);

    const denyRule = summaries.find((s) => s.rule.id === "deniedTools")!;
    expect(denyRule.exceptions).toHaveLength(1);
    expect(formatExceptionLine(denyRule.rule, denyRule.exceptions[0])).toBe("Platform Eng also blocks Bash(curl *)");
  });

  it("patches only the edited rule path and preserves custom native keys", () => {
    const original = {
      claude_code: {
        hooks: { PreToolUse: [{ matcher: "Bash", hooks: [] }] },
        env: { ANTHROPIC_BASE_URL: "https://proxy.example.com" },
        permissions: { allow: ["Read"] },
      },
      codex: { approval_policy: "on-request" },
    };

    const next = patchRuleValue(original, "disableBypassMode", true);
    expect(extractRuleValue(next, "disableBypassMode")).toBe(true);
    expect((next.claude_code as Record<string, unknown>).hooks).toEqual(original.claude_code.hooks);
    expect((next.claude_code as Record<string, unknown>).env).toEqual(original.claude_code.env);
    expect(((next.claude_code as Record<string, unknown>).permissions as Record<string, unknown>).allow).toEqual([
      "Read",
    ]);
    expect(next.codex).toEqual(original.codex);
    expect(hasCustomNativeKeys(next)).toBe(true);
  });

  it("detects when a config has no custom keys outside guided rules", () => {
    const guidedOnly = {
      claude_code: {
        allowManagedMcpServersOnly: true,
        permissions: { disableBypassPermissionsMode: "disable", deny: ["WebFetch"] },
      },
    };
    expect(hasCustomNativeKeys(guidedOnly)).toBe(false);
    expect(POLICY_RULES.filter((r) => r.core)).toHaveLength(6);
  });
});
