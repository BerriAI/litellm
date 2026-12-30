import { act, fireEvent, screen, waitFor, within } from "@testing-library/react";
import userEvent, { PointerEventsCheckLevel } from "@testing-library/user-event";
import type { ReactElement } from "react";
import { renderWithProviders, testQueryClient } from "@/../tests/test-utils";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { toAgent } from "@/components/agents/types";
import i18n from "@/i18n/i18n";
import zhCN from "@/i18n/locales/zh-CN.json";
import { toast } from "@/lib/toast";
import { DiscoveredAgents } from "./DiscoveredAgents";

vi.mock("@/app/(dashboard)/hooks/useAuthorized", () => ({
  default: () => ({ accessToken: "test-token", userId: "admin", userRole: "Admin" }),
}));

// The adapter's reset also runs on later renders, where it can drop a filter change.
const render = (ui: ReactElement, searchParams = "") =>
  renderWithProviders(ui, { resetUrlUpdateQueueOnMount: false, searchParams });

const aws = {
  source_id: "aws",
  provider: "aws_agentcore",
  account: "111122223333",
  region: "us-east-1",
  project: null,
  name: "AWS Production",
  credential_name: "aws-production",
  scope: "111122223333/us-east-1",
  state: "active",
  revision: 1,
  inventory_revision: 1,
  due: "2026-01-01T00:00:00Z",
  attempted: "2026-01-01T00:00:00Z",
  successful_finish: "2026-01-01T00:00:00Z",
  result: "succeeded",
  error: null,
  eligible: null,
  retry_after: null,
  scanning: false,
  stale: null,
};
const azure = {
  ...aws,
  source_id: "azure",
  provider: "azure_foundry",
  account: "contoso",
  region: null,
  project: "finance",
  name: "Azure Finance",
  credential_name: "azure-finance",
  scope: "contoso/finance",
};
const vertex = {
  ...aws,
  source_id: "vertex",
  provider: "vertex_ai",
  account: null,
  region: "us-central1",
  project: "contoso-ml",
  name: "Vertex Support",
  credential_name: "vertex-support",
  scope: "contoso-ml/us-central1",
};
const never = { ...aws, result: null, successful_finish: null, attempted: null };

const registration = (status: string, reason: string | null, ...names: string[]) => ({
  status,
  reason,
  agents: names.map((name) => ({ name, version: null, kind: "agent" })),
});
const matched = (...names: string[]) => registration("registered", null, ...names);
const none = registration("not_registered", null);
const possible = registration("unknown", "unresolved_registration", "forecaster-blue");
const agent = (name: string, over: object = {}) => ({
  source_id: "aws",
  external_id: `id-${name}`,
  name,
  version: null,
  first_seen: "2026-01-01T00:00:00Z",
  last_seen: "2026-01-01T00:00:00Z",
  missing_since: null,
  registration: none,
  ...over,
});

const failure = (code: string, status: number) => Response.json({ detail: { code } }, { status });

const field = (key: string, label: string, required = true) => ({ key, label, field_type: "text", required });
const agentType = (agent_type: string, ...credential_fields: object[]) => ({
  agent_type,
  agent_type_display_name: agent_type,
  description: agent_type,
  logo_url: "",
  credential_fields,
  use_a2a_form_fields: false,
});
const secret = (key: string, label: string) => ({ ...field(key, label, false), field_type: "password" });
const agentTypes = [
  agentType(
    "bedrock_agentcore",
    field("agent_runtime_arn", "Agent Runtime ARN"),
    secret("aws_secret_access_key", "AWS Secret Access Key"),
    field("aws_region_name", "AWS Region", false),
    field("aws_role_name", "AWS Role Name", false),
  ),
  agentType(
    "azure_ai_foundry",
    field("agent_id", "Foundry Agent ID"),
    field("api_base", "Project endpoint"),
    field("client_id", "Client ID", false),
  ),
  // As /public/agents/fields answers: the Vertex provider's fields follow the engine's own.
  {
    ...agentType(
      "vertex_agent_engine",
      { ...field("reasoning_engine_id", "Reasoning Engine Resource ID"), include_in_litellm_params: false },
      field("vertex_project", "Vertex Project"),
      field("vertex_location", "Vertex Location"),
      field("api_base", "API Base", false),
      { ...field("vertex_credentials", "Vertex Credentials", false), field_type: "upload" },
    ),
    litellm_params_template: { custom_llm_provider: "vertex_ai" },
    model_template: "vertex_ai/agent_engine/{reasoning_engine_id}",
  },
];

interface Server {
  sources: object[];
  stopped: boolean;
  listed: ReturnType<typeof agent>[];
  missing: ReturnType<typeof agent>[];
  pageSize: number;
  requests: string[];
  created: unknown[];
  credentials: (string | { credential_name: string; credential_info: object })[];
  answer?: (method: string, path: string, query: URLSearchParams) => Response | Promise<Response> | undefined;
}

function serve(initial: Partial<Server> = {}): Server {
  const server: Server = {
    sources: [aws],
    stopped: false,
    listed: [],
    missing: [],
    pageSize: 100,
    requests: [],
    created: [],
    credentials: [],
    ...initial,
  };
  vi.stubGlobal("fetch", (async (input, init) => {
    const url = new URL(String(input), "http://proxy.test");
    const method = init?.method ?? "GET";
    const path = url.pathname.replace(/^.*\/v1\/agents\/discovery/, "");
    server.requests.push(`${method} ${path}`);
    const own = await server.answer?.(method, path, url.searchParams);
    if (own) return own;
    if (url.pathname.endsWith("/public/agents/fields")) return Response.json(agentTypes);
    if (method === "POST" && url.pathname.endsWith("/v1/agents")) {
      server.created.push(JSON.parse(String(init?.body)));
      return Response.json({ agent_id: "agent-2", agent_name: "renewals" });
    }
    if (url.pathname.endsWith("/credentials")) {
      const credentials = server.credentials.map((c) =>
        typeof c === "string" ? { credential_name: c, credential_info: {} } : c,
      );
      return Response.json({ success: true, credentials });
    }
    const health = { sources: server.sources, stopped: server.stopped };
    if (path === "/sources") return Response.json(health);
    if (path === "/inventory") {
      const rows = url.searchParams.get("state") === "missing" ? server.missing : server.listed;
      const start = Number(url.searchParams.get("cursor") ?? 0);
      const next = start + server.pageSize < rows.length ? String(start + server.pageSize) : null;
      return Response.json({ ...health, rows: rows.slice(start, start + server.pageSize), next });
    }
    if (path.endsWith("/sync")) return Response.json({ eligible: new Date().toISOString() }, { status: 202 });
    if (path === "/stop" || path === "/resume") {
      server.stopped = path === "/stop";
      return Response.json({ stopped: server.stopped });
    }
    return Response.json({}, { status: 404 });
  }) satisfies typeof fetch);
  return server;
}

const billingAssistant = {
  agent_id: "agent-1",
  agent_name: "billing-assistant",
  litellm_params: {},
  agent_card_params: {},
  enabled: true,
  execution_mode: "autonomous",
  identity_managed: false,
  jwt_auth_configured: false,
} as const;
const registered = toAgent(billingAssistant);

function open({ canWrite = true, searchParams = "" } = {}) {
  const onOpenAgent = vi.fn();
  const onAgentAdded = vi.fn();
  render(
    <DiscoveredAgents
      token="test-token"
      canWrite={canWrite}
      agents={[registered]}
      onOpenAgent={onOpenAgent}
      onAgentAdded={onAgentAdded}
    />,
    searchParams,
  );
  return { onOpenAgent, onAgentAdded };
}

const agentName = { selector: "span[title]" };
const rowOf = async (name: string) => {
  await screen.findByText(name, agentName);
  return screen.getAllByRole("row").find((row) => within(row).queryByText(name, agentName))!;
};
const names = () =>
  screen
    .getAllByRole("row")
    .slice(1)
    .map((row) => within(row).getAllByRole("cell")[0].textContent);
const button = (name: string | RegExp) => screen.findByRole("button", { name });
const filterBy = async (...picks: [filter: string, option: string][]) => {
  const user = userEvent.setup({ pointerEventsCheck: PointerEventsCheckLevel.Never });
  await user.click(screen.getByRole("button", { name: "Filters" }));
  for (const [filter, option] of picks) {
    await user.click(await screen.findByRole("combobox", { name: filter }));
    await user.click(await screen.findByRole("option", { name: option }));
  }
  await user.click(screen.getByTestId("filter-drawer-apply"));
};
const refresh = () => userEvent.setup().click(screen.getByRole("button", { name: "Refresh" }));

afterEach(async () => {
  await i18n.changeLanguage("en");
  vi.unstubAllGlobals();
});

describe("Discovered agents table", () => {
  it("says for each agent whether LiteLLM has it", async () => {
    serve({
      listed: [
        agent("billing_assistant", { registration: matched("billing-assistant") }),
        agent("forecaster", { registration: possible }),
        agent("fraud_review"),
        agent("returns", { registration: registration("unknown", "lookup_unavailable") }),
        agent("old_scan", { registration: registration("unknown", "stale_source") }),
        agent("twins", { registration: matched("first-twin", "second-twin", "third-twin") }),
      ],
    });
    open();
    expect(within(await rowOf("billing_assistant")).getByRole("button", { name: "billing-assistant" })).toBeVisible();
    expect(await rowOf("forecaster")).toHaveTextContent("Not added");
    expect(await rowOf("fraud_review")).toHaveTextContent("Not added");
    expect(await rowOf("returns")).toHaveTextContent("Couldn't check");
    expect(await rowOf("old_scan")).toHaveTextContent("Not added");
    expect(await rowOf("twins")).toHaveTextContent("first-twin+2");
    expect(screen.queryByText(/not registered/i)).not.toBeInTheDocument();
  });

  it("offers Add only where no LiteLLM agent is certain", async () => {
    serve({
      listed: [
        agent("billing_assistant", { registration: matched("billing-assistant") }),
        agent("forecaster", { registration: possible }),
        agent("fraud_review"),
        agent("returns", { registration: registration("unknown", "lookup_unavailable") }),
      ],
    });
    open();
    await rowOf("fraud_review");
    expect(screen.getAllByRole("button", { name: /^Add / }).map((b) => b.getAttribute("aria-label"))).toEqual([
      "Add forecaster",
      "Add fraud_review",
    ]);
  });

  it("opens a matched agent from its name", async () => {
    serve({ listed: [agent("billing_assistant", { registration: matched("billing-assistant") })] });
    const { onOpenAgent } = open();
    await userEvent.setup().click(await button("billing-assistant"));
    expect(onOpenAgent.mock.calls).toEqual([["agent-1"]]);
  });

  it("puts agents that are not added first, then matched ones, each by name", async () => {
    serve({
      listed: [
        agent("a_matched", { registration: matched("billing-assistant") }),
        agent("b_possible", { registration: possible }),
        agent("z_none"),
        agent("c_none"),
      ],
    });
    open();
    await rowOf("z_none");
    expect(names()).toEqual(["b_possible", "c_none", "z_none", "a_matched"]);
    await userEvent.setup().click(screen.getByRole("button", { name: "Agent" }));
    await waitFor(() => expect(names()).toEqual(["a_matched", "b_possible", "c_none", "z_none"]));
  });

  it("searches by agent name, cloud ID and account name", async () => {
    serve({
      sources: [aws, azure],
      listed: [agent("fraud_review"), agent("travel", { source_id: "azure", external_id: "asst_42" })],
    });
    open();
    await rowOf("travel");
    const search = screen.getByPlaceholderText("Search agents or accounts");
    for (const [term, found] of [
      ["fraud", ["fraud_review"]],
      ["asst_42", ["travel"]],
      ["azure fin", ["travel"]],
    ] as const) {
      fireEvent.change(search, { target: { value: term } });
      await waitFor(() => expect(names()).toEqual(found));
    }
    fireEvent.change(search, { target: { value: "nothing-like-it" } });
    expect(await screen.findByText("No matching agents")).toBeVisible();
    fireEvent.change(search, { target: { value: "" } });
    await waitFor(() => expect(names()).toEqual(["fraud_review", "travel"]));
  });

  it.each([
    ["unmatched", [agent("done", { registration: matched("billing-assistant") })], "Every agent is in LiteLLM"],
    [
      "unmatched",
      [agent("unsure", { registration: registration("unknown", "lookup_unavailable") })],
      "No matching agents",
    ],
    ["matched", [agent("fresh")], "No matching agents"],
    ["removed", [], "No removed agents"],
    ["", [], "No agents found"],
  ])("says what an empty list means when the status filter is %j", async (status, listed, words) => {
    serve({ listed });
    open({ searchParams: status && `?discovered_filter_status=${status}` });
    expect(await screen.findByText(words)).toBeVisible();
  });

  it("shows 25 agents a page", async () => {
    serve({ listed: Array.from({ length: 26 }, (_, i) => agent(`agent-${String(i).padStart(2, "0")}`)) });
    open();
    await rowOf("agent-00");
    expect(names()).toHaveLength(25);
    await userEvent.setup().click(screen.getByRole("button", { name: /next page/i }));
    await waitFor(() => expect(names()).toEqual(["agent-25"]));
  });
});

describe("Filtering", () => {
  const listed = [
    agent("aws_added", { registration: matched("billing-assistant") }),
    agent("aws_new"),
    agent("azure_new", { source_id: "azure" }),
  ];

  it.each([
    ["Status", "Not added", ["aws_new", "azure_new"]],
    ["Status", "Added", ["aws_added"]],
    ["Cloud", "Azure", ["azure_new"]],
    ["Account", "AWS Production", ["aws_new", "aws_added"]],
  ])("narrows the list by %s: %s", async (filter, option, found) => {
    serve({ sources: [aws, azure], listed });
    open();
    await rowOf("aws_new");
    await filterBy([filter, option]);
    await waitFor(() => expect(names()).toEqual(found));
  });

  it("combines filters and drops one when its chip is removed", async () => {
    serve({ sources: [aws, azure], listed });
    open();
    await rowOf("aws_new");
    await filterBy(["Status", "Not added"], ["Cloud", "Azure"]);
    await waitFor(() => expect(names()).toEqual(["azure_new"]));
    expect(screen.getByTestId("filter-chip-status")).toHaveTextContent("Status:Not added");
    await userEvent.setup().click(screen.getByRole("button", { name: "Remove Cloud filter" }));
    await waitFor(() => expect(names()).toEqual(["aws_new", "azure_new"]));
    expect(screen.queryByTestId("filter-chip-cloud")).not.toBeInTheDocument();
  });

  it("restores filters from the URL", async () => {
    serve({ sources: [aws, azure], listed });
    open({ searchParams: "?discovered_filter_status=unmatched&discovered_filter_account=aws" });
    await rowOf("aws_new");
    expect(names()).toEqual(["aws_new"]);
    expect(screen.getByTestId("filter-chip-account")).toHaveTextContent("Account:AWS Production");
  });

  it("reads removed agents only when asked and offers no Add for them", async () => {
    const server = serve({ listed, missing: [agent("retired_bot", { missing_since: "2026-01-02T00:00:00Z" })] });
    open();
    await rowOf("aws_new");
    const inventoryReads = () => server.requests.filter((r) => r === "GET /inventory").length;
    expect(inventoryReads()).toBe(1);
    await filterBy(["Status", "Removed from cloud"]);
    expect(await rowOf("retired_bot")).toBeVisible();
    expect(names()).toEqual(["retired_bot"]);
    expect(screen.queryByRole("button", { name: /^Add / })).not.toBeInTheDocument();
  });
});

describe("Loading the list", () => {
  const many = ["a", "b", "c"].map((name) => agent(name));

  it("shows no part of the list until the last API page has arrived", async () => {
    let release!: () => void;
    const held = new Promise<void>((resolve) => (release = resolve));
    const server = serve({
      listed: many,
      pageSize: 2,
      answer: (_, path, query) => (query.get("cursor") ? held.then(() => undefined as never) : undefined),
    });
    open();
    await waitFor(() => expect(server.requests.filter((r) => r === "GET /inventory")).toHaveLength(2));
    expect(screen.queryByText("a", { selector: "span[title]" })).not.toBeInTheDocument();
    await act(async () => release());
    await rowOf("c");
    expect(names()).toEqual(["a", "b", "c"]);
  });

  it("reads every API page", async () => {
    serve({ listed: many, pageSize: 2 });
    open();
    await rowOf("c");
    expect(names()).toEqual(["a", "b", "c"]);
  });

  it("starts over without saying so when the inventory changes halfway", async () => {
    let changed = false;
    serve({
      listed: many,
      pageSize: 2,
      answer: (_, path, query) => {
        if (!query.get("cursor") || changed) return undefined;
        changed = true;
        return failure("inventory_changed", 409);
      },
    });
    open();
    await rowOf("c");
    expect(names()).toEqual(["a", "b", "c"]);
    expect(screen.queryByText(/changed/i)).not.toBeInTheDocument();
  });

  it.each([
    ["a later page fails", () => failure("unavailable", 503)],
    ["the inventory changes five times in a row", () => failure("inventory_changed", 409)],
  ])("offers Retry and shows no rows when %s on a first read", async (_, response) => {
    const server = serve({
      listed: many,
      pageSize: 2,
      answer: (_, path, query) => (query.get("cursor") ? response() : undefined),
    });
    open();
    expect(await screen.findByText("Can't reach the gateway")).toBeVisible();
    expect(screen.queryByText("a", { selector: "span[title]" })).not.toBeInTheDocument();
    server.answer = undefined;
    await userEvent.setup().click(screen.getByRole("button", { name: "Retry" }));
    expect(await rowOf("c")).toBeVisible();
  });

  it("offers Retry when the gateway cannot be reached", async () => {
    const server = serve({ listed: many, answer: () => failure("unavailable", 503) });
    open();
    expect(await screen.findByText("Can't reach the gateway")).toBeVisible();
    server.answer = undefined;
    await userEvent.setup().click(screen.getByRole("button", { name: "Retry" }));
    expect(await rowOf("a")).toBeVisible();
  });

  it.each([401, 403, 404])("clears the list when a read answers %s", async (status) => {
    const server = serve({ listed: many });
    open();
    await rowOf("a");
    server.answer = () => Response.json({ detail: "no" }, { status });
    await refresh();
    expect(await screen.findByText("You no longer have access")).toBeVisible();
    expect(screen.queryByText("a", { selector: "span[title]" })).not.toBeInTheDocument();
  });

  it("closes the accounts panel when access is lost, so the message is not behind it", async () => {
    const server = serve({ listed: many });
    open();
    await rowOf("a");
    const user = userEvent.setup();
    await user.click(screen.getByRole("button", { name: "Cloud accounts" }));
    await user.click(await screen.findByRole("button", { name: /^Actions for / }));
    server.answer = () => failure("unavailable", 401);
    await user.click(await screen.findByRole("menuitem", { name: "Scan now" }));
    expect(await screen.findByText("You no longer have access")).toBeVisible();
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
  });
});

describe("A refresh that fails", () => {
  it("keeps the list, says the gateway cannot be reached and offers Retry", async () => {
    const server = serve({ listed: [agent("fraud_review")] });
    open();
    await rowOf("fraud_review");
    server.answer = () => failure("unavailable", 503);
    const later = Date.now() + 10 * 60_000;
    const clock = vi.spyOn(Date, "now").mockReturnValue(later);
    fireEvent(document, new Event("visibilitychange"));
    expect(await screen.findByText("Can't reach the gateway")).toBeVisible();
    expect(await rowOf("fraud_review")).toBeVisible();
    clock.mockRestore();
    server.answer = undefined;
    await userEvent.setup().click(screen.getByRole("button", { name: "Retry" }));
    await waitFor(() => expect(screen.queryByText("Can't reach the gateway")).not.toBeInTheDocument());
    expect(await rowOf("fraud_review")).toBeVisible();
  });
});

describe("Before there is anything to show", () => {
  it("points to the docs when there are no accounts", async () => {
    serve({ sources: [{ ...aws, state: "retired" }] });
    open();
    expect(await screen.findByText("No cloud accounts yet")).toBeVisible();
    expect(screen.getByRole("link", { name: "Read the docs" })).toHaveAttribute(
      "href",
      "https://docs.litellm.ai/docs/a2a_agent_discovery",
    );
  });

  it("says the accounts are being scanned until each active one has had its first scan", async () => {
    serve({ sources: [never, azure] });
    open();
    expect(await screen.findByText("Scanning your accounts")).toBeVisible();
    expect(screen.queryByText("No agents found")).not.toBeInTheDocument();
  });

  it("does not wait for a paused account or while scanning is off", async () => {
    serve({ sources: [{ ...never, state: "paused" }, azure] });
    open();
    expect(await screen.findByText("No agents found")).toBeVisible();
  });

  it("says when no account could be scanned and opens the accounts", async () => {
    serve({ sources: [{ ...never, result: "failed", error: "denied" }] });
    open();
    expect(await screen.findByText("Couldn't scan your accounts")).toBeVisible();
    const table = screen.getByRole("table");
    await userEvent.setup().click(within(table).getByRole("button", { name: "Cloud accounts" }));
    expect(within(await screen.findByRole("dialog")).getByText("Access denied")).toBeVisible();
  });

  it("says no agents were found when one account was scanned and another failed", async () => {
    serve({ sources: [{ ...never, result: "failed", error: "denied" }, azure] });
    open();
    expect(await screen.findByText("No agents found")).toBeVisible();
  });
});

describe("Scanning from the table", () => {
  it("scans every active account on refresh", async () => {
    const server = serve({ sources: [aws, { ...azure, state: "paused" }, vertex], listed: [agent("a")] });
    open();
    await rowOf("a");
    await refresh();
    await waitFor(() =>
      expect(server.requests.filter((r) => r.endsWith("/sync"))).toEqual([
        "POST /sources/aws/sync",
        "POST /sources/vertex/sync",
      ]),
    );
  });

  it.each([
    ["scanning_stopped", "Scanning is off"],
    ["source_inactive", "This account is paused"],
    ["unavailable", "Can't reach the gateway"],
  ])("says why a scan was refused with %s", async (code, words) => {
    serve({
      listed: [agent("a")],
      answer: (method, path) => (path.endsWith("/sync") ? failure(code, 409) : undefined),
    });
    open();
    await rowOf("a");
    await refresh();
    await waitFor(() => expect(toast.error).toHaveBeenCalledWith(words));
  });

  it("says when a scan will happen if the cloud asked to wait", async () => {
    const later = new Date(Date.now() + 600_000).toISOString();
    serve({
      listed: [agent("a")],
      answer: (_, path) => (path.endsWith("/sync") ? Response.json({ eligible: later }, { status: 202 }) : undefined),
    });
    open();
    await rowOf("a");
    await refresh();
    const words = `Will scan at ${new Date(later).toLocaleTimeString()}`;
    await waitFor(() => expect(toast.info).toHaveBeenCalledWith(words));
  });

  it("shows that scanning is off and turns it on", async () => {
    serve({ stopped: true, listed: [agent("a")] });
    open();
    expect(await screen.findByRole("alert")).toHaveTextContent("Scanning is off");
    expect(screen.queryByRole("button", { name: "Refresh" })).not.toBeInTheDocument();
    await userEvent.setup().click(screen.getByRole("button", { name: "Turn on" }));
    await waitFor(() => expect(screen.queryByText("Scanning is off")).not.toBeInTheDocument());
    expect(screen.getByRole("button", { name: "Refresh" })).toBeEnabled();
  });

  it("gives a read-only administrator no way to change anything", async () => {
    serve({ stopped: true, listed: [agent("a")] });
    open({ canWrite: false });
    await rowOf("a");
    expect(screen.queryByRole("button", { name: /^(Refresh|Turn on|Add )/ })).not.toBeInTheDocument();
    await userEvent.setup().click(screen.getByRole("button", { name: "Cloud accounts" }));
    const panel = await screen.findByRole("dialog");
    expect(within(panel).queryByRole("switch")).not.toBeInTheDocument();
    expect(within(panel).queryByRole("button", { name: /Actions for|Scan now|Pause|Resume/ })).not.toBeInTheDocument();
  });

  it("is worded in Chinese", async () => {
    i18n.addResourceBundle("zh-CN", "translation", zhCN);
    await i18n.changeLanguage("zh-CN");
    serve({ listed: [agent("a")] });
    open();
    await rowOf("a");
    expect(screen.getByRole("button", { name: "刷新" })).toBeVisible();
    expect(screen.getByPlaceholderText("搜索智能体或账户")).toBeVisible();
  });
});

describe("Accounts that could not be read", () => {
  const broken = (over: object, error: string) => ({ ...over, result: "failed", error, stale: "failed" });

  it.each([
    ["one account", [broken(aws, "timeout"), azure], ["Couldn't scan AWS Production", "Scan timed out"]],
    [
      "a denied account",
      [broken(aws, "denied")],
      ["Access denied. Check that the aws-production credential can list agents."],
    ],
    [
      "several accounts",
      [broken(aws, "denied"), broken(azure, "timeout"), vertex],
      ["Couldn't scan 2 accounts", "AWS Production, Azure Finance"],
    ],
  ])("are named in an alert for %s, which opens the accounts", async (_, sources, words) => {
    serve({ sources, listed: [agent("a")] });
    open();
    const alert = await screen.findByRole("alert");
    for (const text of words) expect(alert).toHaveTextContent(text);
    await userEvent.setup().click(within(alert).getByRole("button", { name: "View accounts" }));
    expect(await screen.findByRole("dialog", { name: "Cloud accounts" })).toBeVisible();
  });

  it("drops the alert once nothing is failing", async () => {
    const server = serve({ sources: [broken(aws, "timeout")], listed: [agent("a")] });
    open();
    expect(await screen.findByRole("alert")).toHaveTextContent("Couldn't scan AWS Production");
    server.sources = [aws];
    const clock = vi.spyOn(Date, "now").mockReturnValue(Date.now() + 10 * 60_000);
    fireEvent(document, new Event("visibilitychange"));
    await waitFor(() => expect(screen.queryByRole("alert")).not.toBeInTheDocument());
    clock.mockRestore();
  });
});

async function openFormFor(name: string) {
  const user = userEvent.setup({ pointerEventsCheck: PointerEventsCheckLevel.Never });
  await user.click(await button(`Add ${name}`));
  await user.click(await screen.findByRole("button", { name: "More options" }));
  await screen.findByRole("textbox", { name: /Agent Name/ });
}

describe("Adding a discovered agent", () => {
  // The test client is shared and never refetches, so one test's saved credentials would reach the next.
  beforeEach(() => testQueryClient.clear());

  const found = [
    agent("fraud_review", { external_id: "arn:aws:bedrock-agentcore:us-east-1:111122223333:runtime/fraud-1" }),
    agent("travel-desk", { source_id: "azure", external_id: "contoso/finance/travel-desk" }),
    agent("renewals", { source_id: "vertex", external_id: "projects/1/locations/us-central1/reasoningEngines/7" }),
  ];

  it.each([
    ["fraud_review", { "Agent Runtime ARN": "arn:aws:bedrock-agentcore:us-east-1:111122223333:runtime/fraud-1" }],
    [
      "travel-desk",
      {
        "Foundry Agent ID": "travel-desk",
        "Project endpoint": "https://contoso.services.ai.azure.com/api/projects/finance",
      },
    ],
    [
      "renewals",
      {
        "Reasoning Engine Resource ID": "projects/1/locations/us-central1/reasoningEngines/7",
        "Vertex Project": "contoso-ml",
        "Vertex Location": "us-central1",
      },
    ],
  ])("fills the Add New Agent form for %s from what the cloud said", async (name, fields) => {
    serve({ sources: [aws, azure, vertex], listed: found });
    open();
    await openFormFor(name);
    const form = await screen.findByRole("dialog");
    expect(await within(form).findByRole("textbox", { name: /Agent Name/ })).toHaveValue(name);
    for (const [label, value] of Object.entries(fields)) {
      expect(await within(form).findByRole("textbox", { name: new RegExp(label) })).toHaveValue(value);
    }
  });

  it("creates a Google engine with its project and region", async () => {
    const engine = found[2];
    const server = serve({ sources: [{ ...vertex, region: "europe-west4" }], listed: [engine] });
    open();
    const user = userEvent.setup({ pointerEventsCheck: PointerEventsCheckLevel.Never });
    await openFormFor("renewals");
    const form = await screen.findByRole("dialog");
    await within(form).findByRole("textbox", { name: /Vertex Location/ });
    for (const name of [/^Next/, /^Next/, /^Next/, /Create Agent/]) {
      await user.click(await within(form).findByRole("button", { name }));
    }
    await waitFor(() => expect(server.created).toHaveLength(1));
    expect(server.created[0]).toMatchObject({
      litellm_params: {
        model: `vertex_ai/agent_engine/${engine.external_id}`,
        vertex_project: "contoso-ml",
        vertex_location: "europe-west4",
      },
    });
    expect(server.created[0]).not.toHaveProperty("litellm_params.litellm_credential_name");
  });

  const cases = [
    ["fraud_review", "aws-production", "AWS"],
    ["travel-desk", "azure-finance", "Azure"],
    ["renewals", "vertex-support", "Google Cloud"],
  ] as const;

  const dialog = () => screen.getByRole("dialog");
  const confirm = () => within(dialog()).getByRole("button", { name: "Add agent" });
  const nameField = () => within(dialog()).getByRole("textbox", { name: "Name" });
  const keyField = () => within(dialog()).getByRole("combobox", { name: "Credential (optional)" });
  const createOf = (method: string, path: string) => method === "POST" && path.endsWith("/v1/agents");
  const scanned = ["aws-production", "azure-finance", "vertex-support"];

  async function openDialogFor(name: string) {
    const user = userEvent.setup({ pointerEventsCheck: PointerEventsCheckLevel.Never });
    await user.click(await button(`Add ${name}`));
    return user;
  }

  async function pickKey(user: ReturnType<typeof userEvent.setup>, key: string) {
    await user.click(keyField());
    await user.click(await screen.findByRole("option", { name: key }));
  }

  it.each(cases)("adds %s with no key, as the full form would", async (name, scan, cloud) => {
    const server = serve({ sources: [aws, azure, vertex], listed: found, credentials: scanned });
    const { onAgentAdded, onOpenAgent } = open();
    await openFormFor(name);
    const form = dialog();
    await within(form).findByRole("textbox", { name: /Agent Runtime ARN|Foundry Agent ID|Vertex Location/ });
    const filled = userEvent.setup({ pointerEventsCheck: PointerEventsCheckLevel.Never });
    for (const step of [/^Next/, /^Next/, /^Next/, /Create Agent/]) {
      await filled.click(await within(form).findByRole("button", { name: step }));
    }
    await waitFor(() => expect(server.created).toHaveLength(1));
    await filled.keyboard("{Escape}");
    await waitFor(() => expect(screen.queryByRole("dialog")).not.toBeInTheDocument());
    onAgentAdded.mockClear();
    vi.mocked(toast.success).mockClear();

    const user = await openDialogFor(name);
    expect(keyField()).toHaveValue("");
    expect(dialog()).toHaveTextContent(`If you skip it, LiteLLM uses the server's own ${cloud} access.`);
    await user.click(confirm());

    await waitFor(() => expect(onAgentAdded).toHaveBeenCalledTimes(1));
    expect(server.created[1]).toEqual(server.created[0]);
    expect(JSON.stringify(server.created)).not.toContain(scan);
    expect(JSON.stringify(server.created)).not.toContain("litellm_credential_name");
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
    const [message, options] = vi.mocked(toast.success).mock.calls[0];
    expect(message).toBe("renewals added");
    renderWithProviders(<>{options?.description}</>);
    await user.click(screen.getByRole("button", { name: "Open agent" }));
    expect(onOpenAgent).toHaveBeenCalledWith("agent-2");
  });

  it.each(cases)("adds %s with only the name of the picked key", async (name, scan) => {
    const server = serve({ sources: [aws, azure, vertex], listed: found, credentials: [...scanned, "contoso-calls"] });
    open();
    const user = await openDialogFor(name);

    await pickKey(user, "contoso-calls");
    await user.click(confirm());

    await waitFor(() => expect(server.created).toHaveLength(1));
    expect(server.created[0]).toMatchObject({ litellm_params: { litellm_credential_name: "contoso-calls" } });
    expect(JSON.stringify(server.created)).not.toContain(scan);
  });

  it("does not offer a key that any discovery account scans with", async () => {
    const retired = { ...azure, state: "retired" };
    serve({ sources: [aws, retired, vertex], listed: [found[0]], credentials: [...scanned, "contoso-calls"] });
    open();
    const user = await openDialogFor("fraud_review");

    await user.click(keyField());

    await screen.findByRole("option", { name: "contoso-calls" });
    expect(screen.getAllByRole("option").map((option) => option.textContent)).toEqual(["None", "contoso-calls"]);
  });

  const saved = (credential_name: string, custom_llm_provider: string) => ({
    credential_name,
    credential_info: { custom_llm_provider },
  });
  const byProvider = [
    "no-provider",
    saved("in-house", "my-own-gateway"),
    saved("openai", "OpenAI"),
    saved("gemini-key", "Google_AI_Studio"),
    saved("bedrock-ui", "Bedrock"),
    saved("bedrock-api", "bedrock"),
    saved("sagemaker", "SageMaker"),
    saved("foundry-ui", "Azure_AI_Studio"),
    saved("azure-api", "azure"),
    saved("vertex-ui", "Vertex_AI"),
    saved("vertex-api", "vertex_ai"),
  ];

  it.each([
    ["fraud_review", ["bedrock-ui", "bedrock-api", "sagemaker"]],
    ["travel-desk", ["foundry-ui", "azure-api"]],
    ["renewals", ["vertex-ui", "vertex-api"]],
  ])("offers %s the credentials for its cloud and the ones that name no known provider", async (name, own) => {
    serve({ sources: [aws, azure, vertex], listed: found, credentials: byProvider });
    open();
    const user = await openDialogFor(name);

    await user.click(keyField());

    await screen.findByRole("option", { name: "no-provider" });
    const offered = screen.getAllByRole("option").map((option) => option.textContent);
    expect(offered).toEqual(["None", "no-provider", "in-house", ...own]);
  });

  it("hides More options while a credential is picked, and brings it back when it is cleared", async () => {
    serve({ listed: [found[0]], credentials: ["contoso-calls"] });
    open();
    const user = await openDialogFor("fraud_review");
    const moreOptions = () => within(dialog()).queryByRole("button", { name: "More options" });
    expect(moreOptions()).toBeInTheDocument();

    await pickKey(user, "contoso-calls");
    expect(moreOptions()).not.toBeInTheDocument();

    await pickKey(user, "None");
    expect(moreOptions()).toBeInTheDocument();
  });

  it("sends one request on a double click and holds the dialog until it answers", async () => {
    let finish = (_: Response) => {};
    let creates = 0;
    const server = serve({ listed: [found[0]] });
    server.answer = (method, path) => {
      if (!createOf(method, path)) return undefined;
      creates += 1;
      return new Promise<Response>((resolve) => (finish = resolve));
    };
    const { onAgentAdded } = open();
    const user = await openDialogFor("fraud_review");

    fireEvent.click(confirm());
    fireEvent.click(confirm());

    await waitFor(() => expect(creates).toBe(1));
    expect(confirm()).toBeDisabled();
    await user.keyboard("{Escape}");
    expect(dialog()).toBeInTheDocument();
    await act(async () => finish(Response.json({ agent_id: "agent-2", agent_name: "fraud_review" })));
    await waitFor(() => expect(onAgentAdded).toHaveBeenCalledTimes(1));
    expect(creates).toBe(1);
  });

  it.each([
    ["this server", 400, "Agent with name fraud_review already exists"],
    ["another server worker", 409, "Agent name or Entra application is already registered"],
  ])("keeps what was typed and marks the name when %s holds it", async (_, status, detail) => {
    let taken = true;
    const server = serve({ listed: [found[0]], credentials: ["contoso-calls"] });
    server.answer = (method, path) =>
      createOf(method, path) && taken ? Response.json({ detail }, { status }) : undefined;
    const { onAgentAdded } = open();
    const user = await openDialogFor("fraud_review");
    await pickKey(user, "contoso-calls");

    await user.click(confirm());

    expect(await within(dialog()).findByRole("alert")).toHaveTextContent("An agent named fraud_review already exists");
    expect(nameField()).toHaveValue("fraud_review");
    expect(nameField()).toHaveAttribute("aria-invalid", "true");
    expect(keyField()).toHaveValue("contoso-calls");
    expect(onAgentAdded).not.toHaveBeenCalled();
    taken = false;
    fireEvent.change(nameField(), { target: { value: "fraud-review-2" } });
    expect(within(dialog()).queryByRole("alert")).not.toBeInTheDocument();
    await user.click(confirm());
    await waitFor(() => expect(server.created).toHaveLength(1));
    expect(server.created[0]).toMatchObject({
      agent_name: "fraud-review-2",
      litellm_params: { litellm_credential_name: "contoso-calls" },
    });
  });

  it("says in the dialog that the agent types cannot be loaded", async () => {
    const down = Response.json({}, { status: 500 });
    const server = serve({
      listed: [found[0]],
      answer: (_, path) => (path.endsWith("/public/agents/fields") ? down.clone() : undefined),
    });
    open();
    const user = await openDialogFor("fraud_review");

    await user.click(confirm());

    expect(await within(dialog()).findByRole("alert")).toHaveTextContent("Couldn't load agent types");
    expect(server.created).toEqual([]);
  });

  it("says why any other refusal happened and keeps the dialog", async () => {
    const refused = Response.json({ detail: "Database is read-only" }, { status: 500 });
    serve({ listed: [found[0]], answer: (method, path) => (createOf(method, path) ? refused : undefined) });
    const { onAgentAdded } = open();
    const user = await openDialogFor("fraud_review");

    await user.click(confirm());

    await waitFor(() => expect(toast.fromError).toHaveBeenCalledTimes(1));
    expect(String(vi.mocked(toast.fromError).mock.calls[0][0])).toContain("Database is read-only");
    expect(dialog()).toBeInTheDocument();
    expect(onAgentAdded).not.toHaveBeenCalled();
    await waitFor(() => expect(confirm()).toBeEnabled());
  });

  it("names what a possible match may already be", async () => {
    serve({ listed: [agent("forecaster", { registration: possible })] });
    open();

    await openDialogFor("forecaster");

    expect(dialog()).toHaveTextContent("You may already have it in LiteLLM as forecaster-blue.");
  });

  it("carries the typed name into the full form", async () => {
    serve({ listed: [found[0]] });
    open();
    const user = await openDialogFor("fraud_review");
    fireEvent.change(nameField(), { target: { value: "fraud-desk" } });

    await user.click(within(dialog()).getByRole("button", { name: "More options" }));

    expect(await screen.findByRole("textbox", { name: /Agent Name/ })).toHaveValue("fraud-desk");
  });
});
