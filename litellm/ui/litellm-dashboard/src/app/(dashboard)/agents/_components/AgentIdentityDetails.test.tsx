import { screen } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { renderWithProviders, testQueryClient } from "../../../../../tests/test-utils";
import { apiClient } from "@/components/networking";
import { AgentIdentityDetails } from "./AgentIdentityDetails";

vi.mock("@/components/networking", () => ({ apiClient: { get: vi.fn() } }));

const identity = {
  provider: "microsoft_entra",
  tenant_id: "11111111-1111-4111-8111-111111111111",
  client_id: "22222222-2222-4222-8222-222222222222",
};

const status = {
  enabled: true,
  execution_mode: "autonomous",
  last_authenticated_at: "2026-09-24T12:00:00Z",
};

describe("agent identity evidence", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    testQueryClient.clear();
  });

  it("shows persisted application identity evidence and links to the current logs route", async () => {
    vi.mocked(apiClient.get).mockResolvedValue(status);
    renderWithProviders(<AgentIdentityDetails agentId="native" identity={identity} accessToken="admin" isAdmin />);
    expect(await screen.findByText(/Last authenticated identity match:/)).toBeInTheDocument();
    expect(screen.getByText(/Application \(Client\) ID:/)).toBeInTheDocument();
    expect(screen.queryByText(/Workload principal ID:/)).not.toBeInTheDocument();
    expect(screen.getByRole("link", { name: "View request logs" })).toHaveAttribute("href", "/ui/logs/");
    expect(apiClient.get).toHaveBeenCalledWith("/v1/agents/native/identity", { accessToken: "admin" });
  });

  it("does not request or show administrator identity evidence to ordinary users", () => {
    renderWithProviders(
      <AgentIdentityDetails agentId="native" identity={identity} accessToken="user" isAdmin={false} />,
    );
    expect(screen.queryByRole("region", { name: "Agent Identity" })).not.toBeInTheDocument();
    expect(apiClient.get).not.toHaveBeenCalled();
  });

  it("shows an Okta binding's authorization server, client ID and scopes", async () => {
    vi.mocked(apiClient.get).mockResolvedValue(status);
    const okta = {
      provider: "okta",
      issuer: "https://example.okta.com/oauth2/aus1agents",
      client_id: "0oa1AgentClient",
      required_scopes: ["agents:invoke"],
    };
    renderWithProviders(<AgentIdentityDetails agentId="okta" identity={okta} accessToken="admin" isAdmin />);
    expect(await screen.findByText(/Last authenticated identity match:/)).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: "Agent Identity: Okta" })).toBeInTheDocument();
    expect(screen.getByText(okta.issuer)).toBeInTheDocument();
    expect(screen.getByText(okta.client_id)).toBeInTheDocument();
    expect(screen.getByText(/Required scopes: agents:invoke/)).toBeInTheDocument();
    expect(screen.queryByText(/Enterprise application Object ID:/)).not.toBeInTheDocument();
    expect(screen.getByText(/validated Okta token matching this binding/)).toBeInTheDocument();
  });

  it("describes an Okta binding without required scopes as accepting any scope", async () => {
    vi.mocked(apiClient.get).mockResolvedValue(status);
    const okta = {
      provider: "okta",
      issuer: "https://example.okta.com/oauth2/aus1agents",
      client_id: "0oa1AgentClient",
      required_scopes: [],
    };
    renderWithProviders(<AgentIdentityDetails agentId="okta" identity={okta} accessToken="admin" isAdmin />);
    expect(await screen.findByText("Required scopes: Any scope")).toBeInTheDocument();
  });

  it.each([
    { label: "configured", workload_principal_id: "wlp1AgentPrincipal", expected: "wlp1AgentPrincipal" },
    { label: "null", workload_principal_id: null, expected: "Not configured" },
    { label: "omitted", workload_principal_id: undefined, expected: "Not configured" },
  ])("shows the Okta workload principal ID when $label", async ({ workload_principal_id, expected }) => {
    vi.mocked(apiClient.get).mockResolvedValue(status);
    const okta = {
      provider: "okta",
      issuer: "https://example.okta.com/oauth2/aus1agents",
      client_id: "0oa1AgentClient",
      ...(workload_principal_id !== undefined ? { workload_principal_id } : {}),
      required_scopes: [],
    };
    renderWithProviders(<AgentIdentityDetails agentId="okta" identity={okta} accessToken="admin" isAdmin />);
    const row = await screen.findByText(/Workload principal ID:/);
    expect(row).toHaveTextContent(`Workload principal ID: ${expected}`);
  });

  it("shows a SPIFFE binding's SPIFFE ID, trust domain and issuer", async () => {
    vi.mocked(apiClient.get).mockResolvedValue(status);
    const stored = {
      provider: "spiffe",
      issuer: "http://spire.example",
      tenant_id: "poc.example",
      client_id: "spiffe://poc.example/agents/research-bot",
      agent_id: "spiffe",
      active: true,
      revision: "rev",
      required_scopes: [],
      required_roles: [],
    };
    renderWithProviders(<AgentIdentityDetails agentId="spiffe" identity={stored} accessToken="admin" isAdmin />);
    expect(await screen.findByText(/Last authenticated identity match:/)).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: "Agent Identity: SPIFFE" })).toBeInTheDocument();
    expect(screen.getByText(/SPIFFE ID:/)).toHaveTextContent("SPIFFE ID: spiffe://poc.example/agents/research-bot");
    expect(screen.getByText(/Trust domain:/)).toHaveTextContent("Trust domain: poc.example");
    expect(screen.getByText(/Issuer:/)).toHaveTextContent("Issuer: http://spire.example");
    expect(screen.queryByText(/Client ID:/)).not.toBeInTheDocument();
    expect(screen.getByText(/validated JWT-SVID matching this binding/)).toBeInTheDocument();
  });
});
