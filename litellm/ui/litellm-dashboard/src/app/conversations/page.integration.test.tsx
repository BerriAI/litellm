import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { NuqsTestingAdapter } from "nuqs/adapters/testing";
import { StrictMode } from "react";
import { afterEach, expect, it, vi } from "vitest";
import { uiHref } from "@/utils/uiHref";
import ConversationsPage from "./page";

const { settings, replace, buildAuthorizeUrl, registerOAuthClient } = vi.hoisted(() => ({
  settings: { enabled: true, newChat: true, loading: false },
  replace: vi.fn(),
  buildAuthorizeUrl: vi.fn(({ serverId }: { serverId: string }) => `http://gateway.test/oauth/${serverId}/authorize`),
  registerOAuthClient: vi.fn(async () => ({ client_id: "registered-client" })),
}));

vi.mock("next/navigation", () => ({ useRouter: () => ({ replace }) }));

vi.mock("@/app/(dashboard)/hooks/uiSettings/useUISettings", () => ({
  useUISettings: () => ({
    data: { values: { enable_chat_ui: settings.enabled, enable_new_chat_ui: settings.newChat } },
    isLoading: settings.loading,
  }),
}));

vi.mock("@/app/(dashboard)/hooks/useAuthorized", () => ({
  default: () => ({ accessToken: "test-session" }),
}));

vi.mock("@/components/networking", () => ({
  getGatewayBaseUrl: () => "http://gateway.test",
  getGlobalLitellmHeaderName: () => "Authorization",
  buildMcpOAuthAuthorizeUrl: buildAuthorizeUrl,
  registerMcpOAuthClient: registerOAuthClient,
  exchangeMcpOAuthToken: vi.fn(),
  storeMCPOAuthUserCredential: vi.fn(),
}));

afterEach(() => {
  settings.enabled = true;
  settings.newChat = true;
  settings.loading = false;
  replace.mockClear();
  buildAuthorizeUrl.mockClear();
  registerOAuthClient.mockClear();
  vi.unstubAllGlobals();
});

it("redirects a disabled Chat deep link without loading conversation data", async () => {
  settings.enabled = false;
  const fetchGateway = vi.fn();
  vi.stubGlobal("fetch", fetchGateway);
  render(
    <NuqsTestingAdapter searchParams="?conversation=saved">
      <ConversationsPage />
    </NuqsTestingAdapter>,
  );
  await waitFor(() => expect(replace).toHaveBeenCalled());
  expect(screen.queryByRole("textbox")).not.toBeInTheDocument();
  expect(fetchGateway).not.toHaveBeenCalled();
});

it("sends a deep link to the existing Chat page until the new Chat is opted into", async () => {
  settings.newChat = false;
  const fetchGateway = vi.fn();
  vi.stubGlobal("fetch", fetchGateway);
  render(
    <NuqsTestingAdapter searchParams="?conversation=saved">
      <ConversationsPage />
    </NuqsTestingAdapter>,
  );
  await waitFor(() => expect(replace).toHaveBeenCalledWith(uiHref("chat")));
  expect(screen.queryByRole("textbox")).not.toBeInTheDocument();
  expect(fetchGateway).not.toHaveBeenCalled();
});

it.each([
  { backend: "gpt-5.6-sol", model: { model: "gpt-5.6-sol" }, binding: { default_model: "gpt-5.6-sol" } },
  { backend: "Renewal assistant", model: {}, binding: { a2a_agent_id: "renewal" } },
])("starts $backend with Enter, updates the title, and renders streamed lists", async ({ backend, model, binding }) => {
  const prefix = "/v1/litellm-chat";
  const record = { id: "created", title: "New chat", default_model: null, a2a_agent_id: null, ...binding };
  const requests: unknown[] = [];
  const fetchGateway = vi.fn(async (input: string | Request | URL, init?: RequestInit) => {
    const path = new URL(input instanceof Request ? input.url : input).pathname;
    if (path === "/v1/models") return Response.json({ data: [{ id: "gpt-5.6-sol" }] });
    if (path === `${prefix}/mcp-servers`) {
      return Response.json([
        { id: "lookup", name: "Lookup", logo_url: "https://example.com/lookup.svg" },
        { id: "no-logo", name: "No logo" },
      ]);
    }
    if (path === `${prefix}/a2a-agents`) {
      return model.model
        ? Response.json({ detail: "Agents disabled" }, { status: 403 })
        : Response.json([{ id: "renewal", name: "Renewal assistant" }]);
    }
    if (path === `${prefix}/conversations/${record.id}`) {
      return Response.json({ ...record, title: requests.length > 1 ? "What comes next?" : record.title, messages: [] });
    }
    if (path === `${prefix}/conversations`) {
      if (init?.method !== "POST") return Response.json({ items: [], next_cursor: null });
      requests.push(JSON.parse(String(init.body)));
      return Response.json(record, { status: 201 });
    }
    if (path !== `${prefix}/vercel-ai/chat`) throw new Error(`Unexpected request: ${path}`);
    requests.push(JSON.parse(String(init?.body)));
    const events = [
      { type: "start", messageId: `reply-${requests.length}` },
      ...(model.model
        ? [
            {
              type: "tool-input-available",
              toolCallId: "tool-one",
              toolName: "lookup__search",
              providerMetadata: { litellm: { mcpServerId: "lookup" } },
              input: {},
              dynamic: true,
              providerExecuted: true,
            },
            { type: "tool-output-available", toolCallId: "tool-one", output: { status: "complete" }, dynamic: true },
          ]
        : []),
      { type: "text-start", id: "text" },
      { type: "text-delta", id: "text", delta: "Next steps:\n-" },
      {
        type: "text-delta",
        id: "text",
        delta: " Ask for feedback\n- Agree on a date\n\n• Send a note\n• Log it\n\n3. Review\n4. Follow up",
      },
      { type: "text-end", id: "text" },
      { type: "finish" },
    ];
    const stream = events.map((event) => `data: ${JSON.stringify(event)}\n\n`).join("") + "data: [DONE]\n\n";
    return new Response(stream, {
      headers: { "content-type": "text/event-stream", "x-vercel-ai-ui-message-stream": "v1" },
    });
  });
  vi.stubGlobal("fetch", fetchGateway);

  render(
    <StrictMode>
      <NuqsTestingAdapter hasMemory>
        <ConversationsPage />
      </NuqsTestingAdapter>
    </StrictMode>,
  );
  expect(screen.getByRole("link", { name: "Back to dashboard" })).toHaveAttribute("href");
  fireEvent.click(await screen.findByRole("button", { name: "Conversation backend" }));
  const option = await screen.findByRole("menuitemradio", { name: new RegExp(backend) });
  if (model.model) expect(within(option).getByRole("img")).toHaveAttribute("src", expect.stringContaining("openai"));
  fireEvent.click(option);
  if (model.model) {
    fireEvent.click(screen.getByRole("button", { name: "Tools" }));
    const lookup = await screen.findByRole("menuitemcheckbox", { name: "Lookup" });
    expect(within(lookup).getByAltText(/Lookup/)).toHaveAttribute("src", "https://example.com/lookup.svg");
    expect(within(screen.getByRole("menuitemcheckbox", { name: "No logo" })).getByTestId("mcp-plug")).toBeVisible();
    fireEvent.click(lookup);
    fireEvent.keyDown(screen.getByRole("menuitemcheckbox", { name: "Lookup" }), { key: "Escape" });
    expect(within(screen.getByRole("button", { name: "Tools" })).getByAltText(/Lookup/)).toHaveAttribute(
      "src",
      "https://example.com/lookup.svg",
    );
  } else {
    expect(screen.queryByRole("button", { name: "Tools" })).not.toBeInTheDocument();
  }
  const draft = screen.getByRole("textbox", { name: "Draft message" });
  fireEvent.keyDown(draft, { key: "Enter" });
  expect(screen.getByRole("button", { name: "Start chat" })).toBeDisabled();
  fireEvent.change(draft, { target: { value: "What comes next?" } });
  expect(fireEvent.keyDown(draft, { key: "Enter", shiftKey: true })).toBe(true);
  expect(requests).toHaveLength(0);
  fireEvent.keyDown(draft, { key: "Enter" });

  await screen.findByRole("button", { name: "Send" });
  const transcript = screen.getByLabelText("Conversation messages");
  if ("a2a_agent_id" in binding) {
    expect(screen.queryByRole("button", { name: "Model for this turn" })).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Tools" })).not.toBeInTheDocument();
  } else {
    expect(within(transcript).getByRole("status")).toHaveTextContent("lookup__searchDone");
    expect(within(within(transcript).getByRole("status")).getByAltText(/Lookup/)).toHaveAttribute(
      "src",
      "https://example.com/lookup.svg",
    );
    const row = within(within(transcript).getByRole("status"));
    fireEvent.error(row.getByAltText(/Lookup/));
    expect(row.getByTestId("mcp-plug")).toBeVisible();
  }
  const [bullets, numbered] = within(transcript).getAllByRole("list");
  expect(bullets.tagName).toBe("UL");
  expect(numbered.tagName).toBe("OL");
  expect(numbered).toHaveAttribute("start", "3");
  const items = (list: HTMLElement) =>
    within(list)
      .getAllByRole("listitem")
      .map((item) => item.textContent?.trim());
  expect(items(bullets)).toEqual(["Ask for feedback", "Agree on a date", "Send a note", "Log it"]);
  expect(items(numbered)).toEqual(["Review", "Follow up"]);
  expect(requests).toEqual([
    binding,
    {
      id: record.id,
      trigger: "submit-message",
      messages: [{ id: expect.any(String), role: "user", parts: [{ type: "text", text: "What comes next?" }] }],
      ...model,
      ...(model.model && { mcp_server_ids: ["lookup"] }),
    },
  ]);
  expect(await screen.findByRole("heading", { name: "What comes next?" })).toBeVisible();
  expect(screen.getByRole("button", { name: "What comes next?" })).toBeVisible();
  await waitFor(() => expect(screen.queryByRole("button", { name: "Stop" })).not.toBeInTheDocument());
  const composer = screen.getByRole("textbox", { name: "Message" });
  fireEvent.change(composer, { target: { value: "Another\nquestion" } });
  expect(fireEvent.keyDown(composer, { key: "Enter", shiftKey: true })).toBe(true);
  expect(requests).toHaveLength(2);
  fireEvent.keyDown(composer, { key: "Enter" });
  await waitFor(() => expect(requests).toHaveLength(3));
  expect(requests[2]).toMatchObject({
    ...(model.model && { mcp_server_ids: ["lookup"] }),
    messages: expect.arrayContaining([
      expect.objectContaining({ role: "user", parts: [{ type: "text", text: "Another\nquestion" }] }),
    ]),
  });
});

it("restores the catalog logo on a saved tool call even when the tool name does not identify the server", async () => {
  const fetchGateway = vi.fn(async (input: string | Request | URL) => {
    const path = new URL(input instanceof Request ? input.url : input).pathname;
    if (path === "/v1/models") return Response.json({ data: [{ id: "gpt-5.6-sol" }] });
    if (path.endsWith("/mcp-servers")) {
      return Response.json([{ id: "lookup", name: "Lookup", logo_url: "https://example.com/lookup.svg" }]);
    }
    if (path.endsWith("/a2a-agents")) return Response.json([]);
    if (path.endsWith("/conversations")) return Response.json({ items: [], next_cursor: null });
    if (!path.endsWith("/conversations/saved")) throw new Error(`Unexpected request: ${path}`);
    const conversation = {
      id: "saved",
      title: "Saved tool call",
      default_model: "gpt-5.6-sol",
      a2a_agent_id: null,
      messages: [
        {
          id: "reply",
          role: "assistant",
          parts: [
            {
              type: "dynamic-tool",
              toolCallId: "tool-one",
              toolName: "provider_safe_name",
              callProviderMetadata: { litellm: { mcpServerId: "lookup" } },
              state: "output-available",
              input: {},
              output: {},
            },
          ],
        },
      ],
    };
    return Response.json(conversation);
  });
  vi.stubGlobal("fetch", fetchGateway);

  render(
    <NuqsTestingAdapter searchParams="?conversation=saved">
      <ConversationsPage />
    </NuqsTestingAdapter>,
  );

  const row = await screen.findByRole("status");
  expect(row).toHaveTextContent("provider_safe_nameDone");
  expect(within(row).getByAltText(/Lookup/)).toHaveAttribute("src", "https://example.com/lookup.svg");
});

it("collapses several finished tool calls into one summary with each server's logo once", async () => {
  const call = (id: string, server: string) => ({
    type: "dynamic-tool",
    toolCallId: id,
    toolName: `${server}__${id}`,
    callProviderMetadata: { litellm: { mcpServerId: server } },
    state: "output-available",
    input: {},
    output: {},
  });
  const saved = {
    id: "saved",
    title: "Saved tool calls",
    default_model: "gpt-5.6-sol",
    a2a_agent_id: null,
    messages: [
      {
        id: "reply",
        role: "assistant",
        parts: [
          { type: "step-start" },
          call("search", "crm"),
          { type: "step-start" },
          call("account", "crm"),
          call("tickets", "desk"),
          { type: "text", text: "Northwind is most at risk." },
        ],
      },
    ],
  };
  const fetchGateway = vi.fn(async (input: string | Request | URL) => {
    const path = new URL(input instanceof Request ? input.url : input).pathname;
    if (path === "/v1/models") return Response.json({ data: [{ id: "gpt-5.6-sol" }] });
    if (path.endsWith("/mcp-servers")) {
      return Response.json([
        { id: "crm", name: "CRM", logo_url: "https://example.com/crm.svg" },
        { id: "desk", name: "Desk", logo_url: "https://example.com/desk.svg" },
      ]);
    }
    if (path.endsWith("/a2a-agents")) return Response.json([]);
    if (path.endsWith("/conversations")) return Response.json({ items: [], next_cursor: null });
    if (!path.endsWith("/conversations/saved")) throw new Error(`Unexpected request: ${path}`);
    return Response.json(saved);
  });
  vi.stubGlobal("fetch", fetchGateway);

  render(
    <NuqsTestingAdapter searchParams="?conversation=saved">
      <ConversationsPage />
    </NuqsTestingAdapter>,
  );

  const summary = await screen.findByRole("button", { name: /Used 3 tools/ });
  expect(summary).toHaveAttribute("aria-expanded", "false");
  expect(
    within(screen.getByTestId("tool-avatars"))
      .getAllByRole("img", { hidden: true })
      .map((logo) => logo.getAttribute("src")),
  ).toEqual(["https://example.com/crm.svg", "https://example.com/desk.svg"]);
  expect(screen.queryByRole("status")).not.toBeInTheDocument();

  fireEvent.click(summary);

  expect(summary).toHaveAttribute("aria-expanded", "true");
  expect(screen.getAllByRole("status").map((row) => row.textContent)).toEqual([
    "crm__searchDone",
    "crm__accountDone",
    "desk__ticketsDone",
  ]);
  expect(screen.getByText("Northwind is most at risk.")).toBeVisible();
});

it("links to Integrations and supports per-user OAuth connect and disconnect in the tools picker", async () => {
  const deletedUrls: string[] = [];
  const fetchGateway = vi.fn(async (input: string | Request | URL, init?: RequestInit) => {
    const url = input instanceof Request ? input.url : String(input);
    const path = new URL(url).pathname;
    if (path === "/v1/models") return Response.json({ data: [{ id: "claude-sonnet" }] });
    if (path.endsWith("/a2a-agents")) return Response.json([]);
    if (path.endsWith("/conversations")) return Response.json({ items: [], next_cursor: null });
    if (path.endsWith("/mcp-servers")) {
      return Response.json([
        { id: "jira", name: "Jira", requires_user_oauth: true, oauth_connected: true },
        { id: "linear", name: "Linear", requires_user_oauth: true, oauth_connected: false },
      ]);
    }
    if (path === "/v1/mcp/server/jira/oauth-user-credential" && init?.method === "DELETE") {
      deletedUrls.push(path);
      return Response.json({ status: "revoked" });
    }
    throw new Error(`Unexpected request: ${init?.method ?? "GET"} ${path}`);
  });
  vi.stubGlobal("fetch", fetchGateway);

  render(
    <NuqsTestingAdapter hasMemory>
      <ConversationsPage />
    </NuqsTestingAdapter>,
  );

  expect(screen.getByRole("link", { name: "Integrations" })).toHaveAttribute("href", uiHref("chat/integrations"));

  const toolsTrigger = await screen.findByRole("button", { name: "Tools" });
  fireEvent.click(toolsTrigger);

  const jiraOption = await screen.findByRole("menuitemcheckbox", { name: "Jira" });
  expect(screen.queryByRole("menuitemcheckbox", { name: "Linear" })).not.toBeInTheDocument();
  expect(screen.getByRole("menuitem", { name: "Manage integrations" })).toHaveAttribute(
    "href",
    uiHref("chat/integrations"),
  );

  fireEvent.click(jiraOption);
  expect(toolsTrigger).toHaveTextContent("Tools (1)");

  fireEvent.click(screen.getByRole("button", { name: "Disconnect Jira" }));
  await waitFor(() => expect(deletedUrls).toEqual(["/v1/mcp/server/jira/oauth-user-credential"]));
  expect(await screen.findByRole("button", { name: "Connect Jira" })).toBeVisible();
  expect(toolsTrigger).not.toHaveTextContent("Tools (1)");

  fireEvent.click(screen.getByRole("button", { name: "Connect Linear" }));
  await waitFor(() => expect(buildAuthorizeUrl).toHaveBeenCalledWith(expect.objectContaining({ serverId: "linear" })));
});
