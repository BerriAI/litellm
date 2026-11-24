import { render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import type { MCPServer } from "@/components/mcp_tools/types";
import { AuthProfileGrantPicker } from "./AuthProfileGrantPicker";

const servers = [
  { server_id: "tickets", server_name: "Tickets", additional_auth: [{ id: "bots", auth_type: "api_key" }] },
] as MCPServer[];

const renderPicker = (userRole: string | null | undefined, value: unknown) =>
  render(<AuthProfileGrantPicker userRole={userRole} value={value} onChange={vi.fn()} reachedServers={servers} />);

describe("AuthProfileGrantPicker", () => {
  it("lets a proxy admin choose profiles", () => {
    renderPicker("proxy_admin", { tickets: "bots" });

    expect(screen.getByLabelText("Tickets")).toHaveTextContent("bots");
  });

  it.each([
    ["an internal user", "internal_user"],
    ["a viewer", "proxy_admin_viewer"],
    ["an unknown role", null],
  ])("shows nothing to %s", (_name, role) => {
    renderPicker(role, { tickets: "bots" });

    expect(screen.queryByText("Auth profile per server")).not.toBeInTheDocument();
  });

  it("says the saved choices could not be read instead of showing a picker that would hide them", () => {
    renderPicker("proxy_admin", "unreadable");

    expect(screen.getByText(/could not be read/)).toBeInTheDocument();
    expect(screen.queryByLabelText("Tickets")).not.toBeInTheDocument();
  });
});
