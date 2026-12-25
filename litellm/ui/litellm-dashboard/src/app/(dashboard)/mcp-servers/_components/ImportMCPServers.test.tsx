import { beforeEach, describe, expect, it, vi } from "vitest";
import { fireEvent, screen } from "@testing-library/react";

import { renderWithProviders } from "../../../../../tests/test-utils";
import { importMCPServers } from "@/components/networking";
import { ApiError } from "@/lib/http/client";
import ImportMCPServers from "./ImportMCPServers";

vi.mock("@/components/networking", () => ({ importMCPServers: vi.fn() }));

const REFUSAL = "Only a proxy admin can do this. No role includes it.";
const GENERIC = "Import request failed. Check the proxy logs for details.";

beforeEach(() => {
  vi.clearAllMocks();
  vi.spyOn(console, "error").mockImplementation(() => {});
});

describe("ImportMCPServers when the import fails", () => {
  it.each([
    { who: "a role", showsRefusal: true, status: 403, shown: REFUSAL },
    { who: "a role", showsRefusal: true, status: 500, shown: GENERIC },
    { who: "anyone else", showsRefusal: false, status: 403, shown: GENERIC },
  ])("tells $who after a $status: $shown", async ({ showsRefusal, status, shown }) => {
    vi.mocked(importMCPServers).mockRejectedValue(new ApiError(REFUSAL, status, { detail: { error: REFUSAL } }));
    renderWithProviders(
      <ImportMCPServers
        accessToken="access-token"
        open
        onClose={vi.fn()}
        onImported={vi.fn()}
        showsRefusal={showsRefusal}
      />,
    );

    fireEvent.change(screen.getByRole("textbox"), {
      target: { value: '{"mcpServers":{"a":{"url":"https://example.com/mcp"}}}' },
    });
    fireEvent.click(screen.getByRole("button", { name: /^Import/ }));

    expect(await screen.findByText(shown)).toBeInTheDocument();
  });
});
