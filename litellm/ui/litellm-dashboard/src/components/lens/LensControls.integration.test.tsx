import { useState } from "react";
import { fireEvent, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { components } from "@/lib/http/schema";
import { toast } from "@/lib/toast";
import { jsonResponse, renderWithProviders, testQueryClient } from "../../../tests/test-utils";
import { LensControls, LensCreateField } from "./LensControls";
import type { LensPolicy } from "./lensPolicy";

const service: components["schemas"]["ServiceConnection"] = {
  browser_url: "",
  configured: true,
  connected: true,
  release: "test",
  url: "https://lens.example.com",
  status: { credentials_ready: true, protocol_version: 7, public_contract: 1, release: "test", storage_ready: true },
};

function EditableKey({ onChange }: { onChange: (policy: LensPolicy) => Promise<void> }) {
  const [policy, setPolicy] = useState<LensPolicy>(null);
  return (
    <LensControls
      kind="key"
      policy={policy}
      teamPolicy={false}
      canEdit
      href="/ui/lens?tab=traces&api_key_hash=key-hash"
      onPolicyChange={async (next) => {
        await onChange(next);
        setPolicy(next);
      }}
    />
  );
}

beforeEach(() => {
  testQueryClient.clear();
  vi.stubGlobal("fetch", vi.fn().mockResolvedValue(jsonResponse(service)));
});

afterEach(() => {
  vi.unstubAllGlobals();
});

describe("Lens controls", () => {
  it.each(["team", "key"] as const)(
    "shows an unknown inherited %s policy when the global status is unavailable",
    async (kind) => {
      vi.stubGlobal("fetch", vi.fn().mockResolvedValue(jsonResponse({ error: "Unavailable" }, 503)));
      const onChange = vi.fn<(policy: LensPolicy) => Promise<void>>();
      renderWithProviders(<LensControls kind={kind} policy={null} canEdit href="/ui/lens" onPolicyChange={onChange} />);
      expect(await screen.findByText("Unknown")).toBeInTheDocument();
      expect(screen.queryByText("Off", { exact: true })).not.toBeInTheDocument();
      expect(screen.getByText("Lens connection status is unavailable")).toBeInTheDocument();
      const toggle = screen.getByRole("switch", { name: "Lens" });
      expect(toggle).toHaveAttribute("aria-disabled", "true");
      fireEvent.click(toggle);
      expect(onChange).not.toHaveBeenCalled();
      expect(screen.getByRole("link", { name: "Open Lens" })).toBeInTheDocument();
    },
  );

  it.each([
    ["team", true],
    ["team", false],
    ["key", true],
    ["key", false],
  ] as const)("keeps an explicit %s policy of %s visible during a connection-status error", async (kind, policy) => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(jsonResponse({ error: "Unavailable" }, 503)));
    renderWithProviders(<LensControls kind={kind} policy={policy} canEdit href={null} onPolicyChange={vi.fn()} />);
    await screen.findByText("Lens connection status is unavailable");
    expect(screen.getByText(policy ? "On" : "Off", { exact: true })).toBeInTheDocument();
    expect(screen.queryByText("Unknown")).not.toBeInTheDocument();
  });

  it.each([true, false])(
    "keeps the known inherited team setting of %s during a connection-status error",
    async (teamPolicy) => {
      vi.stubGlobal("fetch", vi.fn().mockResolvedValue(jsonResponse({ error: "Unavailable" }, 503)));
      renderWithProviders(
        <LensControls kind="key" policy={null} teamPolicy={teamPolicy} canEdit href={null} onPolicyChange={vi.fn()} />,
      );
      await screen.findByText("Lens connection status is unavailable");
      expect(screen.getByText(teamPolicy ? "On" : "Off", { exact: true })).toBeInTheDocument();
      expect(screen.queryByText("Unknown")).not.toBeInTheDocument();
    },
  );

  it("shows an unknown inherited key policy when the team lookup fails", async () => {
    renderWithProviders(
      <LensControls kind="key" policy={null} teamPolicyStatus="error" canEdit href={null} onPolicyChange={vi.fn()} />,
    );
    const toggle = screen.getByRole("switch", { name: "Lens" });
    await waitFor(() => expect(toggle).toHaveAttribute("aria-busy", "false"));
    expect(screen.getByText("Unknown")).toBeInTheDocument();
    expect(screen.queryByText("On", { exact: true })).not.toBeInTheDocument();
    expect(toggle).toHaveAttribute("aria-disabled", "true");
  });

  it("lets a key override a disabled team and reset to its team setting", async () => {
    const user = userEvent.setup();
    const onChange = vi.fn<(policy: LensPolicy) => Promise<void>>().mockResolvedValue(undefined);
    renderWithProviders(<EditableKey onChange={onChange} />);
    const toggle = screen.getByRole("switch", { name: "Lens" });
    await waitFor(() => expect(toggle).not.toHaveAttribute("aria-disabled", "true"));
    expect(toggle).not.toBeChecked();
    expect(screen.getByText("Uses team setting")).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Use team setting" })).not.toBeInTheDocument();

    await user.click(toggle);
    expect(onChange).toHaveBeenCalledWith(true);
    expect(toggle).toBeChecked();
    expect(screen.getByText("Custom setting")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Use team setting" }));
    expect(onChange).toHaveBeenLastCalledWith(null);
    expect(toggle).not.toBeChecked();
    expect(screen.getByText("Uses team setting")).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Open Lens" })).toHaveAttribute(
      "href",
      "/ui/lens?tab=traces&api_key_hash=key-hash",
    );
  });

  it("keeps the saved state when persistence fails", async () => {
    const user = userEvent.setup();
    const onChange = vi.fn<(policy: LensPolicy) => Promise<void>>().mockRejectedValue(new Error("Denied"));
    renderWithProviders(<EditableKey onChange={onChange} />);
    const toggle = screen.getByRole("switch", { name: "Lens" });
    await waitFor(() => expect(toggle).not.toHaveAttribute("aria-disabled", "true"));
    await user.click(toggle);
    await waitFor(() => expect(toast.fromError).toHaveBeenCalledWith("Lens logging setting could not be saved"));
    expect(toggle).not.toBeChecked();
    expect(toggle).not.toHaveAttribute("aria-disabled", "true");
  });

  it("waits for the inherited team policy before allowing a key override", async () => {
    const onChange = vi.fn<(policy: LensPolicy) => Promise<void>>();
    const controls = {
      kind: "key" as const,
      policy: null,
      canEdit: true,
      href: "/ui/lens?tab=traces&api_key_hash=key-hash",
      onPolicyChange: onChange,
    };
    const { rerender } = renderWithProviders(<LensControls {...controls} teamPolicyStatus="loading" />);
    const toggle = screen.getByRole("switch", { name: "Lens" });
    expect(toggle).toHaveAttribute("aria-disabled", "true");
    expect(toggle).toHaveAttribute("aria-busy", "true");
    fireEvent.click(toggle);
    expect(onChange).not.toHaveBeenCalled();

    rerender(<LensControls {...controls} teamPolicy={false} teamPolicyStatus="ready" />);
    await waitFor(() => expect(toggle).not.toHaveAttribute("aria-disabled", "true"));
    expect(toggle).not.toBeChecked();
    expect(toggle).toHaveAttribute("aria-busy", "false");
  });

  it("does not open an unfiltered dashboard when the entity link is unavailable", () => {
    renderWithProviders(<LensControls kind="key" policy={false} canEdit href={null} onPolicyChange={vi.fn()} />);
    expect(screen.getByRole("button", { name: "Open Lens" })).toBeDisabled();
    expect(screen.queryByRole("link", { name: "Open Lens" })).not.toBeInTheDocument();
  });

  it("keeps historical traces reachable when a read-only user has logging off", async () => {
    const onChange = vi.fn<(policy: LensPolicy) => Promise<void>>();
    renderWithProviders(
      <LensControls
        kind="team"
        policy={false}
        canEdit={false}
        href="/ui/lens?tab=traces&team_id=team-id"
        onPolicyChange={onChange}
      />,
    );
    const toggle = screen.getByRole("switch", { name: "Lens" });
    expect(toggle).toHaveAttribute("aria-disabled", "true");
    expect(toggle).not.toBeChecked();
    fireEvent.click(toggle);
    expect(onChange).not.toHaveBeenCalled();
    expect(screen.getByRole("link", { name: "Open Lens" })).toHaveAttribute(
      "href",
      "/ui/lens?tab=traces&team_id=team-id",
    );
  });

  describe("once an administrator has saved a gateway default", () => {
    const gateway = (
      mine: Partial<components["schemas"]["MyCollection"]>,
      decision?: components["schemas"]["EffectiveCollection"],
    ) =>
      vi.fn(async (input: RequestInfo | URL) => {
        const path = new URL(input instanceof Request ? input.url : String(input), "http://localhost").pathname;
        const status = { enabled: false, source: "gateway", can_change_switches: true, ...mine };
        if (path === "/lens/collection/me") return jsonResponse(status);
        if (path === "/lens/collection/rules")
          return jsonResponse(
            decision ? [{ kind: "key", id: "key-hash", name: "Notebook", setting: null, effective: decision }] : [],
          );
        return jsonResponse(service);
      });
    const key = (policy: LensPolicy, teamPolicy: LensPolicy = null) => (
      <LensControls
        kind="key"
        entityId="key-hash"
        policy={policy}
        teamPolicy={teamPolicy}
        canEdit
        href={null}
        onPolicyChange={vi.fn()}
      />
    );

    it("shows what the gateway decides for the key and which setting decides it", async () => {
      vi.stubGlobal("fetch", gateway({ gateway_default: "everyone" }, { enabled: false, source: "user" }));
      renderWithProviders(key(null, true));
      expect(await screen.findByText("User rule")).toBeInTheDocument();
      expect(screen.getByText("Off", { exact: true })).toBeInTheDocument();
      expect(screen.getByRole("switch", { name: "Lens" })).not.toBeChecked();
    });

    it("follows the Selected only default for a key with no switch of its own", async () => {
      vi.stubGlobal("fetch", gateway({ gateway_default: "selected" }));
      renderWithProviders(key(null));
      expect(await screen.findByText("Off", { exact: true })).toBeInTheDocument();
      expect(screen.getByRole("switch", { name: "Lens" })).not.toHaveAttribute("aria-disabled", "true");
    });

    it.each([
      ["a paused gateway", { gateway_default: "paused" }],
      ["anyone who is not a gateway administrator", { gateway_default: "everyone", can_change_switches: false }],
    ] as const)("keeps the key switch and its reset from changing for %s", async (_case, mine) => {
      const ownSwitch = { enabled: true, source: "key" } as const;
      vi.stubGlobal("fetch", gateway(mine, ownSwitch));
      renderWithProviders(key(true));
      await waitFor(() =>
        expect(screen.getByRole("switch", { name: "Lens" })).toHaveAttribute("aria-disabled", "true"),
      );
      expect(screen.queryByRole("button", { name: "Use inherited setting" })).not.toBeInTheDocument();
    });

    it("lets an administrator reset a key to its inherited setting", async () => {
      const ownSwitch = { enabled: false, source: "key" } as const;
      vi.stubGlobal("fetch", gateway({ gateway_default: "everyone" }, ownSwitch));
      renderWithProviders(key(false));
      expect(await screen.findByRole("button", { name: "Use inherited setting" })).toBeEnabled();
    });
  });
});

describe("Lens field on the create forms", () => {
  const gateway = (mine: Partial<components["schemas"]["MyCollection"]> | null) =>
    vi.fn(async (input: RequestInfo | URL) => {
      const path = new URL(input instanceof Request ? input.url : String(input), "http://localhost").pathname;
      const status = { enabled: true, source: "gateway", gateway_default: null, can_change_switches: true, ...mine };
      return jsonResponse(path === "/lens/collection/me" ? status : service);
    });

  function Field() {
    const [policy, setPolicy] = useState<LensPolicy>(null);
    return (
      <>
        <LensCreateField policy={policy} teamPolicy={false} onChange={setPolicy} />
        <output>{String(policy)}</output>
      </>
    );
  }

  it("explains what Lens is next to the title", async () => {
    vi.stubGlobal("fetch", gateway(null));
    renderWithProviders(<Field />);
    await userEvent.setup().hover(await screen.findByLabelText("question-circle"));
    expect(await screen.findByText(/Lens is LiteLLM's observability suite/)).toBeInTheDocument();
  });

  it("keeps the switch that predicts from the key and team while no gateway default is saved", async () => {
    vi.stubGlobal("fetch", gateway(null));
    renderWithProviders(<Field />);
    const toggle = await screen.findByRole("switch", { name: "Lens" });
    await waitFor(() => expect(toggle).not.toHaveAttribute("aria-disabled", "true"));
    expect(toggle).not.toBeChecked();
    fireEvent.click(toggle);
    expect(screen.getByRole("status")).toHaveTextContent("true");
  });

  it("keeps the switch off limits until the gateway has said whether collection is managed", async () => {
    const answer = Promise.withResolvers<Response>();
    const slow = vi.fn(async (input: RequestInfo | URL) => {
      const path = new URL(input instanceof Request ? input.url : String(input), "http://localhost").pathname;
      return path === "/lens/collection/me" ? answer.promise : jsonResponse(service);
    });
    vi.stubGlobal("fetch", slow);
    renderWithProviders(<Field />);
    const toggle = await screen.findByRole("switch", { name: "Lens" });
    await waitFor(() => expect(slow).toHaveBeenCalledTimes(2));
    expect(toggle).toHaveAttribute("aria-disabled", "true");
    fireEvent.click(toggle);
    expect(screen.getByRole("status")).toHaveTextContent("null");
    const locked = { enabled: true, source: "gateway", gateway_default: "everyone", can_change_switches: false };
    answer.resolve(jsonResponse(locked));
    expect(await screen.findByText("Lens collection follows the gateway's Lens settings.")).toBeInTheDocument();
    expect(screen.getByRole("status")).toHaveTextContent("null");
  });

  it.each([
    ["selected", "true"],
    ["everyone", "false"],
  ] as const)("offers a %s gateway an override that starts opposite to its default", async (mode, first) => {
    vi.stubGlobal("fetch", gateway({ gateway_default: mode }));
    renderWithProviders(<Field />);
    const override = await screen.findByRole("switch", { name: "Set Lens collection for this resource" });
    expect(override).not.toBeChecked();
    expect(screen.getByRole("status")).toHaveTextContent("null");
    fireEvent.click(override);
    expect(screen.getByRole("status")).toHaveTextContent(first);
    fireEvent.click(override);
    expect(screen.getByRole("status")).toHaveTextContent("null");
  });

  it.each([
    [{ gateway_default: "paused" }, "Lens collection is paused for this gateway."],
    [
      { gateway_default: "everyone", can_change_switches: false },
      "Lens collection follows the gateway's Lens settings.",
    ],
  ] as const)("shows no control when the creator cannot set it", async (mine, text) => {
    vi.stubGlobal("fetch", gateway(mine));
    renderWithProviders(<Field />);
    expect(await screen.findByText(text)).toBeInTheDocument();
    expect(screen.queryByRole("switch")).not.toBeInTheDocument();
  });
});
