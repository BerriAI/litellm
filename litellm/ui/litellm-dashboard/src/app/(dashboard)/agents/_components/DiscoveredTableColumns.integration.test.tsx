import { screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { renderWithProviders } from "@/../tests/test-utils";
import { describe, expect, it, vi } from "vitest";
import { DataTable } from "@/components/shared/DataTable";
import { getAgentColumns, type AgentRow } from "./DiscoveredTableColumns";
import type { Registration, Source } from "./discoveryTypes";

const account = { provider: "aws_agentcore", name: "Production", account: "1111", region: "us-east-1", project: null };
const source = account as Source;

const row = (name: string, status: string, reason: string | null, ...linked: string[]): AgentRow => {
  const agents = linked.map((agent) => ({ name: agent, version: "2", kind: "agent" }));
  const seen = { first_seen: "2026-01-01T00:00:00Z", last_seen: "2026-01-01T00:00:00Z", missing_since: null };
  const registration = { status, reason, agents } as Registration;
  return { agent: { source_id: "aws", external_id: `id-${name}`, name, version: null, ...seen, registration }, source };
};

const rows = [
  row("matched", "registered", null, "billing"),
  row("possible", "unknown", "unresolved_registration", "forecaster"),
  row("none", "not_registered", null),
  row("unchecked", "unknown", "lookup_unavailable"),
  row("outdated", "unknown", "stale_source"),
  row("twins", "registered", null, "first", "second"),
];

function open({ canAdd = true } = {}) {
  const onOpenAgent = vi.fn();
  const onAdd = vi.fn();
  const now = Date.parse("2026-01-01T02:00:00Z");
  const agentId = (name: string) => (name === "billing" ? "agent-1" : undefined);
  const deps = { now, agentId, onOpenAgent, onAdd: canAdd ? onAdd : undefined };
  const columns = getAgentColumns(deps);
  renderWithProviders(<DataTable data={rows} columns={columns} />);
  return { onOpenAgent, onAdd };
}

const rowOf = (name: string) => screen.getAllByRole("row").find((tr) => within(tr).queryByTitle(name))!;

describe("Discovered agent columns", () => {
  it.each([
    ["matched", "billing"],
    ["possible", "forecasterPossible"],
    ["none", "None found"],
    ["unchecked", "Couldn't check"],
    ["outdated", "None found"],
    ["twins", "first+1"],
  ])("shows the LiteLLM agent of a %s row as %s", (name, words) => {
    open();
    expect(rowOf(name)).toHaveTextContent(words);
    expect(rowOf(name)).toHaveTextContent("2 h ago");
    expect(within(rowOf(name)).getByRole("img", { name: /AWS/ })).toBeVisible();
  });

  it("links a match only when the Registered tab has that agent", async () => {
    const { onOpenAgent } = open();
    await userEvent.setup().click(screen.getByRole("button", { name: "billing" }));
    expect(onOpenAgent).toHaveBeenCalledWith("agent-1");
    expect(screen.queryByRole("button", { name: "first" })).not.toBeInTheDocument();
  });

  it("offers Add on rows without a certain match, and hands over the row", async () => {
    const { onAdd } = open();
    expect(screen.getAllByRole("button", { name: /^Add / }).map((b) => b.getAttribute("aria-label"))).toEqual([
      "Add possible",
      "Add none",
      "Add outdated",
    ]);
    await userEvent.setup().click(screen.getByRole("button", { name: "Add none" }));
    expect(onAdd).toHaveBeenCalledWith(rows[2]);
  });

  it("offers no Add to someone who cannot register agents", () => {
    open({ canAdd: false });
    expect(screen.queryByRole("button", { name: /^Add / })).not.toBeInTheDocument();
  });
});

describe("a match that is a model", () => {
  it.each([
    ["registered", null, "billingModel"],
    ["unknown", "unresolved_registration", "billingModelPossible"],
  ] as const)(
    "is plain text with a Model badge when %s, never the agent of that name",
    async (status, reason, words) => {
      const seen = { first_seen: "2026-01-01T00:00:00Z", last_seen: "2026-01-01T00:00:00Z", missing_since: null };
      const agents = [{ name: "billing", version: null, kind: "model" }];
      const registration = { status, reason, agents } as Registration;
      const agent = { source_id: "aws", external_id: "id", name: "cloud", version: null, ...seen, registration };
      const agentId = () => "agent-1";
      const deps = { now: Date.parse("2026-01-01T02:00:00Z"), agentId, onOpenAgent: vi.fn() };
      renderWithProviders(<DataTable data={[{ agent, source }]} columns={getAgentColumns(deps)} />);

      expect(rowOf("cloud")).toHaveTextContent(words);
      expect(screen.queryByRole("button", { name: "billing" })).not.toBeInTheDocument();
      await userEvent.setup().click(screen.getByRole("button", { name: /cloud/ }));
      expect(await screen.findByRole("menuitem", { name: "Copy ID" })).toBeInTheDocument();
      expect(screen.queryByRole("menuitem", { name: "Open agent" })).not.toBeInTheDocument();
    },
  );
});
