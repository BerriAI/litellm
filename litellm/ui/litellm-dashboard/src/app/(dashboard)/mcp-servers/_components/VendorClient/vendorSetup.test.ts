import { spawnSync } from "node:child_process";
import { mkdtempSync, readFileSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import { microsoftAppScript, microsoftEndpoints } from "./microsoft";
import { slackAppUrl } from "./slack";

const CALLBACK = "https://gateway.example.com/team/callback";

describe("Slack link", () => {
  it("carries the callback, the scopes and MCP access", () => {
    const url = new URL(slackAppUrl(CALLBACK, ["chat:write", "users:read"]));
    expect(`${url.origin}${url.pathname}`).toBe("https://api.slack.com/apps");
    expect(url.searchParams.get("new_app")).toBe("1");
    expect(JSON.parse(String(url.searchParams.get("manifest_json")))).toEqual({
      display_information: { name: "LiteLLM MCP" },
      oauth_config: { redirect_urls: [CALLBACK], scopes: { user: ["chat:write", "users:read"] } },
      settings: { is_mcp_enabled: true, token_rotation_enabled: false },
    });
  });
});

const FAKE_AZ = `#!/bin/bash
echo "$*" >> "$AZ_LOG"
[[ "$*" == "ad sp "*"--id $AZ_REFUSED -o none" ]] && exit 1
case "$*" in
  "ad app create"*) echo app-1 ;;
  *oauth2PermissionScopes*) [[ "$*" =~ value==\\'([^\\']+)\\' && "\${BASH_REMATCH[1]}" != "$AZ_MISSING" ]] && echo "id-\${BASH_REMATCH[1]}" ;;
  *"credential reset"*) echo "<SECRET>" ;;
  "account show"*) echo tenant-1 ;;
  *admin-consent*) exit 1 ;;
esac
exit 0
`;

const runScript = (script: string, tenant: { missingPermission?: string; missingApp?: string } = {}) => {
  const bin = mkdtempSync(join(tmpdir(), "fake-az-"));
  const log = join(bin, "calls.log");
  writeFileSync(join(bin, "az"), FAKE_AZ, { mode: 0o755 });
  const { stdout } = spawnSync("bash", ["-c", `${script}\necho "shell still open"`], {
    encoding: "utf8",
    env: {
      ...process.env,
      PATH: `${bin}:${process.env.PATH}`,
      AZ_LOG: log,
      AZ_MISSING: tenant.missingPermission ?? "",
      AZ_REFUSED: tenant.missingApp ?? "none",
    },
  });
  return { printed: stdout.trim().split("\n"), calls: readFileSync(log, "utf8").trim().split("\n") };
};

describe("Microsoft script", () => {
  it("makes a new app, asks only for what the chosen servers use, and prints what to paste and approve", () => {
    const { printed, calls } = runScript(microsoftAppScript(CALLBACK, ["microsoft_work_iq", "microsoft_admin"]));
    expect(calls.filter((call) => call.startsWith("ad app create"))).toHaveLength(1);
    const granted = calls.flatMap(
      (call) =>
        call
          .match(/--api (\S+) --api-permissions id-(\S+)=Scope/)
          ?.slice(1)
          .join(" ") ?? [],
    );
    // Checked 2026-12-18 against the Microsoft pages cited in microsoft.ts
    expect(granted).toEqual([
      "fdcc1f02-fc51-4226-8753-f668596af7f7 WorkIQAgent.Ask",
      ...["MCP.Server.Access", "User.Read", "User.Read.All", "Group.Read.All", "Device.Read.All"].map(
        (permission) => `00000003-0000-0000-c000-000000000000 ${permission}`,
      ),
    ]);
    expect(printed).toEqual([
      "Tenant ID: tenant-1",
      "Client ID: app-1",
      "Client secret: <SECRET>",
      "The client secret stops working in one year. Add a new one to the app in Azure before then",
      "Approve the permissions: https://login.microsoftonline.com/tenant-1/adminconsent?client_id=app-1",
      "shell still open",
    ]);
  });

  it("stops before making a secret when a permission is missing, and leaves the admin's shell open", () => {
    const { printed, calls } = runScript(microsoftAppScript(CALLBACK, ["microsoft_admin"]), {
      missingPermission: "MCP.Server.Access",
    });
    expect(printed).toEqual(["shell still open"]);
    expect(calls.join()).not.toContain("credential reset");
  });

  it("names a service Azure could not add and still sets up the others", () => {
    const script = microsoftAppScript(CALLBACK, ["microsoft_work_iq", "microsoft_admin"]);
    const { printed, calls } = runScript(script, { missingApp: "fdcc1f02-fc51-4226-8753-f668596af7f7" });
    expect(printed[0]).toBe(
      "Skipped microsoft_work_iq: Azure could not add its service to this tenant, for the reason above. Users cannot sign in to it",
    );
    expect(printed).toContain("Client secret: <SECRET>");
    const granted = calls.filter((call) => call.startsWith("ad app permission add"));
    expect(granted).toHaveLength(5);
    expect(granted.join()).not.toContain("fdcc1f02");
  });

  it("passes the callback as one value whatever it contains", () => {
    const callback = "https://x.example/cb?a='$(id)'";
    expect(runScript(microsoftAppScript(callback, [])).calls[1]).toContain(`--web-redirect-uris ${callback} --query`);
  });

  it("signs users in through the tenant that owns the app", () => {
    expect(microsoftEndpoints(" contoso.onmicrosoft.com ")).toEqual({
      authorization_url: "https://login.microsoftonline.com/contoso.onmicrosoft.com/oauth2/v2.0/authorize",
      token_url: "https://login.microsoftonline.com/contoso.onmicrosoft.com/oauth2/v2.0/token",
    });
  });
});
