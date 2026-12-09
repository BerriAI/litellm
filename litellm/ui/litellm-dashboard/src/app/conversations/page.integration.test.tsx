import { fireEvent, render, screen, within } from "@testing-library/react";
import { NuqsTestingAdapter } from "nuqs/adapters/testing";
import { StrictMode } from "react";
import { afterEach, expect, it, vi } from "vitest";
import ConversationsPage from "./page";

vi.mock("@/app/(dashboard)/hooks/useAuthorized", () => ({
  default: () => ({ accessToken: "test-session" }),
}));

vi.mock("@/components/networking", () => ({
  getGatewayBaseUrl: () => "http://gateway.test",
  getGlobalLitellmHeaderName: () => "Authorization",
}));

afterEach(() => vi.unstubAllGlobals());

it.each([
  { backend: "English", model: { model: "English" }, binding: { default_model: "English" } },
  { backend: "Renewal assistant", model: {}, binding: { a2a_agent_id: "renewal" } },
])("starts $backend with the drafted message and renders streamed lists", async ({ backend, model, binding }) => {
  const prefix = "/v1/litellm-chat";
  const record = { id: "created", title: "New chat", default_model: null, a2a_agent_id: null, ...binding };
  const requests: unknown[] = [];
  const fetchGateway = vi.fn(async (input: string | Request | URL, init?: RequestInit) => {
    const path = new URL(input instanceof Request ? input.url : input).pathname;
    if (path === "/v1/models") return Response.json({ data: [{ id: "English" }] });
    if (path === `${prefix}/a2a-agents`) return Response.json([{ id: "renewal", name: "Renewal assistant" }]);
    if (path === `${prefix}/conversations/${record.id}`) return Response.json({ ...record, messages: [] });
    if (path === `${prefix}/conversations`) {
      if (init?.method !== "POST") return Response.json({ items: [], next_cursor: null });
      requests.push(JSON.parse(String(init.body)));
      return Response.json(record, { status: 201 });
    }
    if (path !== `${prefix}/vercel-ai/chat`) throw new Error(`Unexpected request: ${path}`);
    requests.push(JSON.parse(String(init?.body)));
    const events = [
      { type: "start", messageId: "reply" },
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
  fireEvent.click(await screen.findByRole("menuitemradio", { name: backend }));
  fireEvent.change(screen.getByRole("textbox", { name: "Draft message" }), { target: { value: "What comes next?" } });
  fireEvent.click(screen.getByRole("button", { name: "Start chat" }));

  await screen.findByRole("button", { name: "Send" });
  const transcript = screen.getByLabelText("Conversation messages");
  if ("a2a_agent_id" in binding) {
    expect(screen.queryByRole("button", { name: "Model for this turn" })).not.toBeInTheDocument();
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
    },
  ]);
});
