import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, expect, it, vi } from "vitest";
import { MCPServerVersionHistory } from "./MCPServerVersionHistory";

afterEach(() => vi.unstubAllGlobals());

it("loads older snapshots and offers rollback for the loaded versions", async () => {
  const entry = (version: number) => ({
    version,
    change_type: "update",
    created_by: "admin",
    created_at: "2026-12-01T00:00:00Z",
  });
  const fetchHistory = vi.fn(async (request: Request) => {
    const beforeVersion = new URL(request.url).searchParams.get("before_version");
    return Response.json(
      beforeVersion === "2" ? [entry(1)] : Array.from({ length: 100 }, (_, index) => entry(101 - index)),
    );
  });
  vi.stubGlobal("fetch", fetchHistory);
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  const user = userEvent.setup();
  render(
    <QueryClientProvider client={client}>
      <MCPServerVersionHistory serverId="server" />
    </QueryClientProvider>,
  );

  await user.click(await screen.findByRole("button", { name: "Load older versions" }));
  const oldest = await screen.findByRole("row", { name: /^1 update/i });
  await user.click(within(oldest).getByRole("button", { name: "Rollback" }));

  expect(screen.getByRole("alertdialog")).toHaveTextContent("Roll back to version 1?");
  expect(screen.queryByRole("button", { name: "Load older versions" })).not.toBeInTheDocument();
});
