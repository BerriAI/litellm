import userEvent from "@testing-library/user-event";
import Papa from "papaparse";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import type { components } from "@/lib/http/schema";
import {
  fireEvent,
  jsonResponse,
  renderWithProviders,
  screen,
  testQueryClient,
  waitFor,
  within,
} from "../../../../../tests/test-utils";
import VSCodeCopilotView from "./VSCodeCopilotView";

type DevelopersResponse = components["schemas"]["VSCodeCopilotDevelopersResponse"];
type TeamSpendResponse = components["schemas"]["VSCodeCopilotTeamSpendResponse"];

const DEVELOPERS: DevelopersResponse = {
  start_date: "2026-11-24",
  end_date: "2026-12-23",
  copilot_seat_required: true,
  developers: [
    {
      user_id: "ada",
      user_email: "ada@example.com",
      user_alias: "Ada Lovelace",
      teams: [{ team_id: "team-core", team_alias: "Core Banking" }],
      extension_version: "2.0.0",
      status: "connected",
      requests: 40,
      spend: 4.2,
      last_active_date: "2026-12-23",
      last_active_day_failed_requests: 0,
      last_request_at: "2026-12-23T10:15:00Z",
    },
    {
      user_id: "grace",
      user_email: "grace@example.com",
      user_alias: null,
      teams: [{ team_id: "team-mobile", team_alias: null }],
      extension_version: null,
      status: "seat_not_connected",
      requests: 7,
      spend: 0.5,
      last_active_date: "2026-12-22",
      last_active_day_failed_requests: 0,
      last_request_at: null,
    },
    {
      user_id: "linus",
      user_email: null,
      user_alias: null,
      teams: [],
      extension_version: "2.0.1",
      status: "failing",
      requests: 3,
      spend: 0,
      last_active_date: "2026-12-20",
      last_active_day_failed_requests: 3,
      last_request_at: null,
    },
  ],
};

const TEAM_SPEND: TeamSpendResponse = {
  start_date: "2026-11-24",
  end_date: "2026-12-23",
  teams: [
    { team_id: "team-core", team_alias: "Core Banking", developers: 4, requests: 120, spend: 30 },
    { team_id: null, team_alias: null, developers: 1, requests: 5, spend: 10 },
  ],
};

const proxy = { developers: () => jsonResponse(DEVELOPERS), teamSpend: () => jsonResponse(TEAM_SPEND) };

const handleRequest = (request: Request): Response => {
  const { pathname } = new URL(request.url);
  if (request.method === "GET" && pathname === "/vscode-copilot/developers") return proxy.developers();
  if (request.method === "GET" && pathname === "/vscode-copilot/team-spend") return proxy.teamSpend();
  return jsonResponse({ detail: `Unexpected request: ${request.method} ${pathname}` }, 404);
};

const downloads: { name: string; blob: Blob }[] = [];

const blobText = (blob: Blob) =>
  new Promise<string>((resolve) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result));
    reader.readAsText(blob);
  });
const blobsByUrl = new Map<string, Blob>();

class DownloadURL extends URL {
  static createObjectURL(blob: Blob): string {
    const url = `blob:download-${blobsByUrl.size}`;
    blobsByUrl.set(url, blob);
    return url;
  }
  static revokeObjectURL(): void {}
}

beforeEach(() => {
  testQueryClient.clear();
  downloads.length = 0;
  blobsByUrl.clear();
  proxy.developers = () => jsonResponse(DEVELOPERS);
  proxy.teamSpend = () => jsonResponse(TEAM_SPEND);
  vi.stubGlobal(
    "fetch",
    vi.fn(async (input: RequestInfo | URL, init?: RequestInit) =>
      handleRequest(input instanceof Request ? input : new Request(new URL(String(input), "http://localhost"), init)),
    ),
  );
  vi.stubGlobal("URL", DownloadURL);
  vi.spyOn(HTMLAnchorElement.prototype, "click").mockImplementation(function (this: HTMLAnchorElement) {
    const blob = blobsByUrl.get(this.href);
    if (blob) downloads.push({ name: this.download, blob });
  });
});

afterEach(() => {
  testQueryClient.clear();
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

describe("VSCodeCopilotView", () => {
  it("defaults the gateway URL to this gateway and downloads exactly the policy it shows", async () => {
    const user = userEvent.setup();
    renderWithProviders(<VSCodeCopilotView />);

    expect(screen.getByRole("textbox", { name: "Gateway URL" })).toHaveValue(window.location.origin);
    fireEvent.change(screen.getByRole("textbox", { name: "Organization" }), { target: { value: "Platform team" } });
    await user.click(screen.getByRole("switch", { name: "Hide models that bypass the gateway" }));

    const shown = screen.getByLabelText("Managed policy").textContent ?? "";
    expect(JSON.parse(shown)).toMatchObject({
      "litellm.gatewayUrl": window.location.origin,
      "litellm.hideModelsOutsideGateway": false,
      "litellm.organization": "Platform team",
    });

    await user.click(screen.getByRole("button", { name: "Download vscode-policy.json" }));
    expect(downloads.map(({ name }) => name)).toEqual(["vscode-policy.json"]);
    expect(await blobText(downloads[0].blob)).toBe(shown);
  });

  it("refuses to hand out a policy whose gateway URL the extension would reject", () => {
    renderWithProviders(<VSCodeCopilotView />);

    fireEvent.change(screen.getByRole("textbox", { name: "Gateway URL" }), {
      target: { value: "gateway.example.com" },
    });

    expect(screen.getByRole("alert")).toHaveTextContent("Enter an http or https URL");
    expect(screen.getByRole("button", { name: "Download vscode-policy.json" })).toBeDisabled();
    expect(screen.queryByRole("button", { name: "Copy policy for MDM" })).not.toBeInTheDocument();
  });

  it("lists the developers the API returns with their status, reason and period", async () => {
    const user = userEvent.setup();
    renderWithProviders(<VSCodeCopilotView />, { searchParams: "?tab=developers" });

    const ada = await screen.findByRole("row", { name: /Ada Lovelace/ });
    expect(ada).toHaveTextContent("ada@example.com");
    expect(ada).toHaveTextContent("Core Banking");
    expect(within(ada).getByText("Connected")).toBeInTheDocument();

    const grace = screen.getByRole("row", { name: /grace@example\.com/ });
    expect(grace).toHaveTextContent("team-mobile");
    expect(within(grace).getByText("Seat not connected")).toBeInTheDocument();
    expect(grace).toHaveTextContent("GitHub Copilot seat not connected");
    expect(grace).toHaveTextContent("Dec 22, 2026");

    const linus = screen.getByRole("row", { name: /linus/ });
    expect(within(linus).getByText("Failing")).toBeInTheDocument();
    expect(linus).toHaveTextContent("All 3 requests on Dec 20, 2026 (UTC) failed");

    expect(screen.getByText("Nov 24, 2026 to Dec 23, 2026")).toBeInTheDocument();
    expect(within(screen.getByRole("group", { name: "need attention" })).getByText("2")).toBeInTheDocument();
    expect(within(screen.getByRole("group", { name: "requests" })).getByText("50")).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: /^Failing/ }));

    expect(screen.getByRole("row", { name: /linus/ })).toBeInTheDocument();
    expect(screen.queryByRole("row", { name: /Ada Lovelace/ })).not.toBeInTheDocument();
  });

  it("never shows 100% connected while one developer still needs attention", async () => {
    const [connected, , failing] = DEVELOPERS.developers;
    const developers = [
      ...Array.from({ length: 199 }, (_, index) => ({ ...connected, user_id: `dev-${index}`, user_alias: null })),
      failing,
    ];
    proxy.developers = () => jsonResponse({ ...DEVELOPERS, developers });
    renderWithProviders(<VSCodeCopilotView />, { searchParams: "?tab=developers" });

    const card = await screen.findByRole("group", { name: "connected" });

    expect(card).toHaveTextContent("99%");
  });

  it("shows the gateway's error when the developers request is refused", async () => {
    proxy.developers = () => jsonResponse({ detail: "Only proxy admins can view VS Code extension rollout data" }, 403);
    renderWithProviders(<VSCodeCopilotView />, { searchParams: "?tab=developers" });

    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent("Could not load developers");
    expect(alert).toHaveTextContent("Only proxy admins can view VS Code extension rollout data");
  });

  it("shows each team's spend and share, labels traffic with no team, and exports the API rows", async () => {
    const user = userEvent.setup();
    renderWithProviders(<VSCodeCopilotView />, { searchParams: "?tab=spend" });

    const core = await screen.findByRole("row", { name: /Core Banking/ });
    expect(core).toHaveTextContent("$30.00");
    expect(within(core).getByRole("meter", { name: "Core Banking" })).toHaveAttribute("aria-valuenow", "75");
    const noTeam = screen.getByRole("row", { name: /No team/ });
    expect(noTeam).toHaveTextContent("$10.00");
    expect(within(noTeam).getByRole("meter", { name: "No team" })).toHaveAttribute("aria-valuenow", "25");
    expect(screen.getByRole("row", { name: /Total/ })).toHaveTextContent("$40.00");

    await user.click(screen.getByRole("button", { name: "Export CSV" }));
    await waitFor(() => expect(downloads).toHaveLength(1));
    const csv = Papa.parse<string[]>(await blobText(downloads[0].blob), { skipEmptyLines: true }).data;
    expect(csv).toEqual([
      ["team_id", "team_alias", "developers", "requests", "spend_usd"],
      ["team-core", "Core Banking", "4", "120", "30"],
      ["", "", "1", "5", "10"],
    ]);
  });
});
