import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { exchangeGitHubCode, githubAppFormAction, openGitHubAppForm, takeGitHubState } from "./github";

const CALLBACK = "https://gateway.example.com/team/callback";

describe("GitHub App", () => {
  beforeEach(() => window.sessionStorage.clear());
  afterEach(() => {
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
    document.body.innerHTML = "";
  });

  it("posts the manifest to GitHub with a state only this tab knows", () => {
    const submit = vi.spyOn(HTMLFormElement.prototype, "submit").mockImplementation(() => undefined);
    openGitHubAppForm(CALLBACK, "acme");

    const form = submit.mock.contexts[0] as HTMLFormElement;
    const state = takeGitHubState();
    expect(form.method).toBe("post");
    expect(form.action).toBe(`https://github.com/organizations/acme/settings/apps/new?state=${state}`);
    const manifest = JSON.parse(String(new FormData(form).get("manifest")));
    expect(manifest).toEqual({
      name: expect.stringMatching(/^LiteLLM MCP .{4}$/),
      url: "https://gateway.example.com",
      redirect_url: `${window.location.origin}${window.location.pathname}`,
      callback_urls: [CALLBACK],
      public: false,
      default_permissions: { contents: "write", issues: "write", pull_requests: "write", metadata: "read" },
    });
    expect(takeGitHubState()).toBeNull();
  });

  it("uses the personal account form when no organization is given", () => {
    expect(githubAppFormAction("  ", "s")).toBe("https://github.com/settings/apps/new?state=s");
  });

  it("keeps only the client and the install link from GitHub's reply", async () => {
    const reply = {
      client_id: "Iv1.abc",
      client_secret: "<SECRET>",
      html_url: "https://github.com/apps/litellm-mcp",
      pem: "<PRIVATE KEY>",
      webhook_secret: "<WEBHOOK>",
    };
    const fetchMock = vi.fn().mockResolvedValue(new Response(JSON.stringify(reply), { status: 201 }));
    vi.stubGlobal("fetch", fetchMock);

    await expect(exchangeGitHubCode("a/b")).resolves.toEqual({
      client_id: "Iv1.abc",
      client_secret: "<SECRET>",
      installUrl: "https://github.com/apps/litellm-mcp/installations/new",
    });
    expect(fetchMock).toHaveBeenCalledExactlyOnceWith(
      "https://api.github.com/app-manifests/a%2Fb/conversions",
      expect.objectContaining({ method: "POST", credentials: "omit" }),
    );
  });

  it("fails when the code was already used", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response("{}", { status: 404 })));
    await expect(exchangeGitHubCode("used")).rejects.toMatchObject({ status: 404 });
  });
});
