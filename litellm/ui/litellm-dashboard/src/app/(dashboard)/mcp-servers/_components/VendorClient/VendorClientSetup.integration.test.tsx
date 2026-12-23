import { spawnSync } from "node:child_process";
import { mkdtempSync, readFileSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { NuqsTestingAdapter } from "nuqs/adapters/testing";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { fetchDiscoverableMCPServers, fetchMCPServers, updateMCPServer } from "@/components/networking";
import type { DiscoverableMCPServer, MCPServer } from "@/components/mcp_tools/types";
import { ApiError } from "@/lib/http/client";
import { toast } from "@/lib/toast";
import { setSecureItem } from "@/utils/secureStorage";
import { useVendorClientSetup } from "./VendorClientSetup";

vi.mock("@/components/networking", () => ({
  fetchDiscoverableMCPServers: vi.fn(),
  fetchMCPServers: vi.fn(),
  updateMCPServer: vi.fn(),
  getProxyBaseUrl: () => "",
  serverRootPath: "",
}));
vi.mock("@/lib/toast", () => ({ toast: { success: vi.fn(), error: vi.fn(), info: vi.fn() } }));

const preset = (name: string, vendor: string, vendorName: string, client: object = {}) =>
  ({
    name,
    title: name,
    oauth_client: {
      vendor,
      vendor_name: vendorName,
      setup_url: `https://${vendor}.example/setup`,
      scopes: [],
      ...client,
    },
  }) as unknown as DiscoverableMCPServer;
const HTTPS_ONLY = "^https:";
const HTTPS_OR_LOOPBACK = "^(https:|http://(localhost|127\\.0\\.0\\.1)[:/])";
const HTTPS_OR_LOCALHOST = "^(https:|http://localhost[:/])";
const catalog = [
  preset("gmail", "google", "Google", { scopes: ["mail.read", "mail.send"], callback_pattern: HTTPS_OR_LOOPBACK }),
  preset("google_drive", "google", "Google", { setup_url: "https://google.example/drive", scopes: ["mail.read"] }),
  preset("github", "github", "GitHub"),
  preset("slack", "slack", "Slack", { scopes: ["chat:write"], callback_pattern: HTTPS_ONLY }),
  preset("azure_devops", "microsoft", "Microsoft", { scopes: ["devops.read"], callback_pattern: HTTPS_OR_LOCALHOST }),
];
const CALLBACK = "https://gateway.example.com/team/callback";
const serves = (oauth_callback_url: string) =>
  vi.mocked(fetchDiscoverableMCPServers).mockResolvedValue({ servers: catalog, categories: [], oauth_callback_url });

const server = (name: string, fields: Partial<MCPServer>) =>
  ({ server_id: `id-${name}`, server_name: name, alias: name, ...fields }) as MCPServer;

const servers = [
  server("gmail", { needs_oauth_client: "gmail" }),
  server("drive", { needs_oauth_client: "google_drive" }),
  server("from_config", { needs_oauth_client: "gmail", is_config: true }),
  server("github", { needs_oauth_client: "github" }),
  server("devops", { needs_oauth_client: "azure_devops" }),
  server("slack", { needs_oauth_client: "slack" }),
  server("notion", { needs_oauth_client: null }),
];

const onSaved = vi.fn().mockResolvedValue(undefined);

const Harness = ({ canEdit, listed }: { canEdit: boolean; listed: MCPServer[] }) => {
  const options = { accessToken: "tok", servers: listed, canEdit, onSaved };
  const setup = useVendorClientSetup(options);
  return (
    <>
      {listed.map((entry) => {
        const add = setup.addClientFor(entry);
        return (
          add && (
            <button key={entry.server_id} onClick={add}>
              add to {entry.alias}
            </button>
          )
        );
      })}
      {setup.dialog}
    </>
  );
};

const renderSetup = (canEdit = true, searchParams = "", listed = servers) => {
  const onUrlUpdate = vi.fn();
  const client = new QueryClient();
  const tree = (list: MCPServer[]) => (
    <NuqsTestingAdapter
      searchParams={searchParams}
      onUrlUpdate={onUrlUpdate}
      resetUrlUpdateQueueOnMount={false}
      hasMemory
    >
      <QueryClientProvider client={client}>
        <Harness canEdit={canEdit} listed={list} />
      </QueryClientProvider>
    </NuqsTestingAdapter>
  );
  const { rerender } = render(tree(listed));
  return Object.assign(onUrlUpdate, { showList: (list: MCPServer[]) => rerender(tree(list)) });
};

const open = async (name: string) => userEvent.click(await screen.findByRole("button", { name: `add to ${name}` }));

const fill = (id: string, secret: string) => {
  fireEvent.change(screen.getByLabelText("Client ID"), { target: { value: id } });
  fireEvent.change(screen.getByLabelText("Client secret"), { target: { value: secret } });
};

const save = () => userEvent.click(screen.getByRole("button", { name: "Save" }));
const closed = () => waitFor(() => expect(screen.queryByRole("dialog")).not.toBeInTheDocument());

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

describe("useVendorClientSetup", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    window.sessionStorage.clear();
    vi.mocked(updateMCPServer).mockResolvedValue({});
    vi.mocked(fetchMCPServers).mockResolvedValue(servers);
    serves(CALLBACK);
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("asks for nothing from someone who cannot edit servers", () => {
    renderSetup(false);
    expect(fetchDiscoverableMCPServers).not.toHaveBeenCalled();
  });

  it("opens the dialog only once the catalog says which servers are the vendor's", async () => {
    const answer = Promise.withResolvers<{ servers: DiscoverableMCPServer[]; categories: string[] }>();
    vi.mocked(fetchDiscoverableMCPServers).mockReturnValue(answer.promise);
    const Opener = () => {
      const options = { accessToken: "tok", servers, canEdit: true, onSaved };
      const setup = useVendorClientSetup(options);
      return (
        <>
          <button onClick={() => setup.open({ vendor: "google", vendor_name: "Google" })}>open Google</button>
          {setup.dialog}
        </>
      );
    };
    render(
      <NuqsTestingAdapter>
        <QueryClientProvider client={new QueryClient()}>
          <Opener />
        </QueryClientProvider>
      </NuqsTestingAdapter>,
    );

    await userEvent.click(screen.getByRole("button", { name: "open Google" }));
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();

    answer.resolve({ servers: catalog, categories: [] });
    expect(await screen.findByText("Used by: gmail, drive")).toBeInTheDocument();
  });

  it("saves one client on every server of the vendor and leaves the others alone", async () => {
    renderSetup();
    await open("gmail");
    expect(screen.getByRole("dialog", { name: "Add a client ID for Google" })).toBeInTheDocument();
    expect(screen.getByText("Used by: gmail, drive")).toBeInTheDocument();
    expect(screen.getByText(CALLBACK)).toBeInTheDocument();
    expect(screen.getByText("Scopes to allow on it: mail.read mail.send")).toBeInTheDocument();
    expect(screen.getAllByRole("link").map((link) => [link.textContent, link.getAttribute("href")])).toEqual([
      ["Open the setup guide for gmail", "https://google.example/setup"],
      ["Open the setup guide for google_drive", "https://google.example/drive"],
    ]);

    fill(" client-1 ", "");
    expect(screen.getByRole("button", { name: "Save" })).toBeDisabled();
    fill(" client-1 ", "<SECRET>");
    await save();

    await closed();
    const credentials = { client_id: "client-1", client_secret: "<SECRET>" };
    expect(vi.mocked(updateMCPServer).mock.calls).toEqual([
      ["tok", { server_id: "id-gmail", credentials }],
      ["tok", { server_id: "id-drive", credentials }],
    ]);
    expect(onSaved).toHaveBeenCalledOnce();
  });

  it("names the servers that failed and retries only those, with the same client", async () => {
    vi.mocked(updateMCPServer).mockImplementation(async (_token, body) => {
      if (body.server_id === "id-drive") throw new ApiError("refused", 400, {});
    });
    renderSetup();
    await open("gmail");
    fill("client-1", "<SECRET>");
    await save();
    expect(await screen.findByText("Not saved for: drive. Save again to retry.")).toBeInTheDocument();
    expect(screen.getByLabelText("Client ID")).toBeDisabled();

    vi.mocked(updateMCPServer).mockClear().mockResolvedValue({});
    await save();
    await closed();
    expect(vi.mocked(updateMCPServer).mock.calls.map(([, body]) => body.server_id)).toEqual(["id-drive"]);
  });

  it("lets the client be corrected after the gateway refused it", async () => {
    vi.mocked(updateMCPServer).mockRejectedValue(new ApiError("refused", 400, {}));
    renderSetup();
    await open("github");
    fill("wrong", "<SECRET>");
    await save();
    await screen.findByText("Not saved for: github. Save again to retry.");
    expect(screen.getByLabelText("Client ID")).toBeEnabled();
  });

  it.each([
    ["another vendor's entry", { needs_oauth_client: "github" }],
    ["an address that takes no client", { needs_oauth_client: null, url: "https://example.com/mcp" }],
  ])("sends nothing to a server moved to %s while the dialog was open", async (_, moved) => {
    vi.mocked(fetchMCPServers).mockResolvedValue([
      server("gmail", moved),
      server("drive", { needs_oauth_client: "google_drive" }),
    ]);
    renderSetup();
    await open("gmail");
    fill("client-1", "<SECRET>");
    await save();
    await closed();
    expect(vi.mocked(updateMCPServer).mock.calls.map(([, body]) => body.server_id)).toEqual(["id-drive"]);
    expect(toast.info).not.toHaveBeenCalled();
  });

  it("keeps a client another admin saved after the page was loaded", async () => {
    vi.mocked(fetchMCPServers).mockResolvedValue([
      server("gmail", { needs_oauth_client: null }),
      server("drive", { needs_oauth_client: "google_drive" }),
    ]);
    renderSetup();
    await open("gmail");
    fill("client-1", "<SECRET>");
    await save();
    await closed();
    expect(vi.mocked(updateMCPServer).mock.calls.map(([, body]) => body.server_id)).toEqual(["id-drive"]);
    expect(toast.info).toHaveBeenCalledWith("Someone else already added a client for gmail. It was kept.");
  });

  it("says so, and claims no save, when every server already has someone else's client", async () => {
    vi.mocked(fetchMCPServers).mockResolvedValue([server("github", { needs_oauth_client: null })]);
    renderSetup();
    await open("github");
    fill("client-1", "<SECRET>");
    await save();
    await closed();
    expect(toast.info).toHaveBeenCalledWith("Someone else already added a client for github. It was kept.");
    expect(toast.success).not.toHaveBeenCalled();
    expect(updateMCPServer).not.toHaveBeenCalled();
  });

  it("stays open and says so when the servers were deleted before the save", async () => {
    vi.mocked(fetchMCPServers).mockResolvedValue([]);
    const { showList } = renderSetup();
    await open("github");
    onSaved.mockImplementationOnce(async () => showList(servers.filter((entry) => entry.alias !== "github")));
    fill("client-1", "<SECRET>");
    await save();
    expect(await screen.findByText("No GitHub server is missing a client ID any more.")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Save" })).toBeDisabled();
    expect(updateMCPServer).not.toHaveBeenCalled();
    expect(toast.success).not.toHaveBeenCalled();
  });

  it("puts the cursor in the client ID field", async () => {
    renderSetup();
    await open("github");
    await waitFor(() => expect(screen.getByLabelText("Client ID")).toHaveFocus());
  });

  it("puts the cursor in the tenant field, the first one, for a Microsoft client", async () => {
    renderSetup();
    await open("devops");
    await waitFor(() => expect(screen.getByLabelText("Tenant ID")).toHaveFocus());
  });

  it("reads the list again after a lost reply before saying a server was not saved", async () => {
    vi.mocked(fetchMCPServers)
      .mockResolvedValueOnce(servers)
      .mockResolvedValue([server("github", { needs_oauth_client: null })]);
    vi.mocked(updateMCPServer).mockRejectedValue(new Error("timeout"));
    renderSetup();
    await open("github");
    fill("client-1", "<SECRET>");
    await save();
    await closed();
    expect(toast.success).toHaveBeenCalledWith("The GitHub servers now have a client ID");
    expect(toast.info).not.toHaveBeenCalled();
  });

  it.each([400, 404])("shows why the gateway refused with HTTP %i and lets the client be corrected", async (status) => {
    vi.mocked(updateMCPServer).mockRejectedValue(new ApiError("MCP Server not found", status, {}));
    renderSetup();
    await open("github");
    fill("client-1", "<SECRET>");
    await save();
    expect(await screen.findByText("MCP Server not found")).toBeInTheDocument();
    expect(screen.getByLabelText("Client ID")).toBeEnabled();
  });

  it("keeps the vendor's name while the list refreshes", async () => {
    const { showList } = renderSetup();
    await open("gmail");
    showList(servers.map((entry) => ({ ...entry, needs_oauth_client: null })));
    expect(screen.getByRole("dialog", { name: "Add a client ID for Google" })).toBeInTheDocument();
  });

  it("retries with the same client when it was saved but the reply was lost, so success is never wrong", async () => {
    vi.mocked(updateMCPServer).mockRejectedValue(new Error("timeout"));
    renderSetup();
    await open("github");
    fill("client-1", "<SECRET>");
    await save();
    await screen.findByText("Not saved for: github. Save again to retry.");
    expect(screen.getByLabelText("Client ID")).toBeDisabled();
    vi.mocked(fetchMCPServers).mockResolvedValue([server("github", { needs_oauth_client: null })]);
    await save();
    await closed();
    expect(updateMCPServer).toHaveBeenCalledOnce();
  });

  it("saves nothing when the server list cannot be read", async () => {
    vi.mocked(fetchMCPServers).mockRejectedValue(new Error("offline"));
    renderSetup();
    await open("github");
    fill("client-1", "<SECRET>");
    await save();
    expect(await screen.findByText("Not saved for: github. Save again to retry.")).toBeInTheDocument();
    expect(screen.getByLabelText("Client ID")).toBeEnabled();
    expect(updateMCPServer).not.toHaveBeenCalled();
  });

  it("cannot be edited or closed while it is saving", async () => {
    let finish = () => {};
    vi.mocked(updateMCPServer).mockImplementation(() => new Promise<void>((resolve) => (finish = resolve)));
    renderSetup();
    await open("github");
    fill("client-1", "<SECRET>");
    await save();
    expect(screen.getByLabelText("Client ID")).toBeDisabled();
    expect(screen.getByRole("button", { name: "Cancel" })).toBeDisabled();
    await userEvent.keyboard("{Escape}");
    expect(screen.getByRole("dialog")).toBeInTheDocument();
    finish();
    await closed();
  });

  it.each([
    ["slack", "slack", "http://localhost:4000/callback", 1],
    ["slack", "slack", "https://gateway.example.com/callback", 0],
    ["microsoft", "devops", "http://gateway.example.com/callback", 1],
    ["microsoft", "devops", "http://localhost:4000/callback", 0],
    ["google", "gmail", "http://gateway.example.com/callback", 1],
    ["google", "gmail", "http://127.0.0.1:4000/callback", 0],
    ["github", "github", "http://gateway.example.com/callback", 0],
  ])("warns only when %s refuses the callback of %s at %s", async (_vendor, name, callback, warnings) => {
    serves(callback);
    renderSetup();
    await open(name);
    expect(screen.getByText(callback)).toBeInTheDocument();
    expect(screen.queryAllByText(/accepts only an HTTPS callback URL/)).toHaveLength(warnings);
  });

  it("opens Slack with the app already filled in", async () => {
    renderSetup();
    await open("slack");
    const url = new URL(screen.getByRole("link", { name: "Create Slack app" }).getAttribute("href")!);
    expect(`${url.origin}${url.pathname}`).toBe("https://api.slack.com/apps");
    expect(url.searchParams.get("new_app")).toBe("1");
    expect(JSON.parse(String(url.searchParams.get("manifest_json")))).toEqual({
      display_information: { name: "LiteLLM MCP" },
      oauth_config: { redirect_urls: [CALLBACK], scopes: { user: ["chat:write"] } },
      settings: { is_mcp_enabled: true, token_rotation_enabled: false },
    });
  });

  it("does not save a tenant ID that has its label pasted with it", async () => {
    renderSetup();
    await open("devops");
    fill("client-1", "<SECRET>");
    fireEvent.change(screen.getByLabelText("Tenant ID"), { target: { value: "Tenant ID: contoso.example" } });
    await save();
    expect(screen.getByLabelText("Tenant ID")).toBeInvalid();
    expect(updateMCPServer).not.toHaveBeenCalled();
  });

  it.each([
    [undefined, ["devops.read", "offline_access"]],
    [{ scopes: ["chosen.by.admin"] }, ["chosen.by.admin", "offline_access"]],
  ])("signs Microsoft users in through the tenant, keeping saved scopes %j", async (credentials, scopes) => {
    const devops = server("devops", { needs_oauth_client: "azure_devops", credentials });
    vi.mocked(fetchMCPServers).mockResolvedValue([devops]);
    renderSetup(true, "", [devops]);
    await open("devops");
    fill("client-1", "<SECRET>");
    expect(screen.getByRole("button", { name: "Save" })).toBeDisabled();
    fireEvent.change(screen.getByLabelText("Tenant ID"), { target: { value: " contoso.example " } });
    await save();
    await closed();
    const base = "https://login.microsoftonline.com/contoso.example/oauth2/v2.0";
    expect(vi.mocked(updateMCPServer).mock.calls).toEqual([
      [
        "tok",
        {
          server_id: "id-devops",
          credentials: { client_id: "client-1", client_secret: "<SECRET>", scopes },
          authorization_url: `${base}/authorize`,
          token_url: `${base}/token`,
        },
      ],
    ]);
  });

  const shownScript = async (callback = CALLBACK) => {
    serves(callback);
    renderSetup();
    await open("devops");
    expect(screen.getByRole("button", { name: "Copy script" })).toBeInTheDocument();
    return screen.getByText(/ad app create/).textContent!;
  };

  it("shows a script that makes a new app, asks only for what Azure DevOps uses, and prints what to paste", async () => {
    const { printed, calls } = runScript(await shownScript());
    expect(calls.filter((call) => call.startsWith("ad app create"))).toHaveLength(1);
    const granted = calls.flatMap(
      (call) =>
        call
          .match(/--api (\S+) --api-permissions id-(\S+)=Scope/)
          ?.slice(1)
          .join(" ") ?? [],
    );
    // Checked 2026-12-18 against the Microsoft page cited in VendorSetupStep.tsx
    expect(granted).toEqual(
      ["repos.read", "wit.read", "wiki.read", "pipelines.read"].map(
        (permission) => `2a72489c-aab2-4b65-b93a-a91edccf33b8 ${permission}`,
      ),
    );
    expect(printed).toEqual([
      "Tenant ID: tenant-1",
      "Client ID: app-1",
      "Client secret: <SECRET>",
      "The client secret stops working in one year. Add a new one to the app in Azure before then",
      "Approve the permissions: https://login.microsoftonline.com/tenant-1/adminconsent?client_id=app-1",
      "shell still open",
    ]);
  });

  it.each([{ missingPermission: "wit.read" }, { missingApp: "2a72489c-aab2-4b65-b93a-a91edccf33b8" }])(
    "shows a script that makes no secret when Azure cannot give %j, and leaves the admin's shell open",
    async (tenant) => {
      const { printed, calls } = runScript(await shownScript(), tenant);
      expect(printed).toEqual(["shell still open"]);
      expect(calls.join()).not.toContain("credential reset");
    },
  );

  it("shows a script that passes the callback as one value whatever it contains", async () => {
    const callback = "https://x.example/cb?a='$(id)'";
    expect(runScript(await shownScript(callback)).calls[1]).toContain(`--web-redirect-uris ${callback} --query`);
  });

  const APP = { client_id: "Iv1.abc", client_secret: "<SECRET>", html_url: "https://github.com/apps/x" };
  const SENT = ["tok", { server_id: "id-github", credentials: { client_id: "Iv1.abc", client_secret: "<SECRET>" } }];
  const installLink = () => screen.findByRole("link", { name: "Install on GitHub" });

  const comeBackFromGitHub = (status = 201, listed = servers) => {
    setSecureItem("litellm-github-app-state", "mine");
    const fetchMock = vi.fn().mockResolvedValue(new Response(JSON.stringify(APP), { status }));
    vi.stubGlobal("fetch", fetchMock);
    const onUrlUpdate = renderSetup(true, "?code=a%2Fb&state=mine&tab=servers", listed);
    return { fetchMock, onUrlUpdate };
  };

  it("posts the app to GitHub with a state only this tab knows", async () => {
    const onSubmit = vi.fn((event: Event) => event.preventDefault());
    document.addEventListener("submit", onSubmit, { once: true });
    renderSetup();
    await open("github");
    await userEvent.type(screen.getByRole("textbox", { name: "Organization (optional)" }), " acme ");
    await userEvent.click(screen.getByRole("button", { name: "Create GitHub App" }));

    const form = onSubmit.mock.calls[0][0].target as HTMLFormElement;
    const state = new URL(form.action).searchParams.get("state");
    expect(form.method).toBe("post");
    expect(form.action).toBe(`https://github.com/organizations/acme/settings/apps/new?state=${state}`);
    const manifest = {
      name: `LiteLLM MCP ${state!.slice(0, 4)}`,
      url: "https://gateway.example.com",
      redirect_url: `${window.location.origin}${window.location.pathname}`,
      callback_urls: [CALLBACK],
      public: false,
      default_permissions: {
        contents: "write",
        issues: "write",
        pull_requests: "write",
        metadata: "read",
        checks: "read",
        statuses: "read",
        members: "read",
      },
    };
    expect(JSON.parse(String(new FormData(form).get("manifest")))).toEqual(manifest);
  });

  it("saves the returned app at once and points to the install page", async () => {
    const { fetchMock, onUrlUpdate } = comeBackFromGitHub();
    expect(await installLink()).toHaveAttribute("href", "https://github.com/apps/x/installations/new");
    expect(vi.mocked(updateMCPServer).mock.calls).toEqual([SENT]);
    expect(fetchMock).toHaveBeenCalledExactlyOnceWith(
      "https://api.github.com/app-manifests/a%2Fb/conversions",
      expect.objectContaining({ method: "POST", credentials: "omit" }),
    );
    await waitFor(() => expect(onUrlUpdate.mock.lastCall?.[0].queryString).toBe("?tab=servers"));
    expect(window.sessionStorage.length).toBe(0);
  });

  it("goes on to the install step when the save arrived but its reply was lost", async () => {
    vi.mocked(updateMCPServer).mockRejectedValue(new Error("timeout"));
    vi.mocked(fetchMCPServers)
      .mockResolvedValueOnce(servers)
      .mockResolvedValue([server("github", { needs_oauth_client: null })]);
    comeBackFromGitHub();
    expect(await installLink()).toBeInTheDocument();
    expect(updateMCPServer).toHaveBeenCalledOnce();
    expect(toast.success).toHaveBeenCalledOnce();
  });

  it("lets a refused save be corrected, and offers no install for a client it did not create", async () => {
    vi.mocked(updateMCPServer).mockRejectedValueOnce(new ApiError("refused", 400, {}));
    comeBackFromGitHub();
    await screen.findByText("Not saved for: github. Save again to retry.");
    fill("another-app", "<SECRET>");
    await save();
    await closed();
    expect(screen.queryByRole("link", { name: "Install on GitHub" })).not.toBeInTheDocument();
  });

  it("keeps the new app on screen without claiming success when another admin was first", async () => {
    vi.mocked(fetchMCPServers).mockResolvedValue([server("github", { needs_oauth_client: null })]);
    comeBackFromGitHub(201, [server("notion", { needs_oauth_client: null })]);
    expect(await screen.findByText(/No GitHub server is missing a client ID any more/)).toBeInTheDocument();
    expect(screen.getByLabelText("Client ID")).toHaveValue("Iv1.abc");
    expect(updateMCPServer).not.toHaveBeenCalled();
    expect(toast.success).not.toHaveBeenCalled();
  });

  it.each(["Cancel", "Close", "Escape"])(
    "asks before %s throws away a new app that another admin's client kept from being saved",
    async (way) => {
      vi.mocked(fetchMCPServers).mockResolvedValue([server("github", { needs_oauth_client: null })]);
      comeBackFromGitHub(201, [server("notion", { needs_oauth_client: null })]);
      await screen.findByText(/No GitHub server is missing a client ID any more/);

      if (way === "Escape") await userEvent.keyboard("{Escape}");
      else await userEvent.click(screen.getByRole("button", { name: way }));
      expect(screen.getByLabelText("Client secret")).toHaveValue("<SECRET>");
      expect(screen.getByText(/GitHub gives this client secret only once/)).toBeInTheDocument();

      await userEvent.click(screen.getByRole("button", { name: "Close without saving" }));
      await closed();
    },
  );

  it("leaves the address alone when no app was started from this tab", async () => {
    const fetchMock = vi.fn();
    vi.stubGlobal("fetch", fetchMock);
    const onUrlUpdate = renderSetup(true, "?code=once&state=mine");
    await screen.findByRole("button", { name: "add to github" });
    expect(toast.error).not.toHaveBeenCalled();
    expect(onUrlUpdate).not.toHaveBeenCalled();
    expect(fetchMock).not.toHaveBeenCalled();
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
  });

  it("makes no call to GitHub for a state it did not send, and keeps the one it did", async () => {
    setSecureItem("litellm-github-app-state", "someone-else");
    const fetchMock = vi.fn();
    vi.stubGlobal("fetch", fetchMock);
    renderSetup(true, "?code=once&state=mine");
    await waitFor(() => expect(toast.error).toHaveBeenCalledOnce());
    expect(window.sessionStorage.length).toBe(1);
    expect(fetchMock).not.toHaveBeenCalled();
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
  });

  it("asks before closing over the only copy of a secret that was not saved", async () => {
    vi.mocked(updateMCPServer).mockRejectedValue(new ApiError("refused", 400, {}));
    comeBackFromGitHub();
    await screen.findByText("Not saved for: github. Save again to retry.");

    await userEvent.keyboard("{Escape}");
    await userEvent.keyboard("{Escape}");
    expect(screen.getByLabelText("Client secret")).toHaveValue("<SECRET>");
    expect(screen.getByText(/GitHub gives this client secret only once/)).toBeInTheDocument();

    await userEvent.click(screen.getByRole("button", { name: "Close without saving" }));
    await closed();
  });

  it.each(["https://github.com/acme", "github.com/acme", "acme corp"])(
    "does not build a GitHub address out of %s",
    async (typed) => {
      renderSetup();
      await open("github");
      await userEvent.type(screen.getByRole("textbox", { name: "Organization (optional)" }), typed);

      expect(screen.getByText("Enter only the organization's name, not its address.")).toBeInTheDocument();
      expect(screen.getByRole("button", { name: "Create GitHub App" })).toBeDisabled();
    },
  );

  it("saves nothing when GitHub refuses the code", async () => {
    comeBackFromGitHub(404);
    await waitFor(() => expect(toast.error).toHaveBeenCalledOnce());
    expect(updateMCPServer).not.toHaveBeenCalled();
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
  });
});
