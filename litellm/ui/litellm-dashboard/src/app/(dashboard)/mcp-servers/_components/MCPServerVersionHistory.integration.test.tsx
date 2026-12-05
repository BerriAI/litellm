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

it("keeps all loaded versions when rollback shifts the page boundary", async () => {
  let latest = 101;
  const listRequests: (string | null)[] = [];
  vi.stubGlobal(
    "fetch",
    vi.fn(async (request: Request) => {
      if (request.method === "POST") {
        latest += 1;
        return Response.json({ restored_version: 1 });
      }
      const before = new URL(request.url).searchParams.get("before_version");
      listRequests.push(before);
      const start = before === null ? latest : Number(before) - 1;
      return Response.json(
        Array.from({ length: Math.min(100, start) }, (_, index) => ({
          version: start - index,
          change_type: start - index === 102 ? "rollback" : "update",
          created_by: "admin",
          created_at: "2026-12-01T00:00:00Z",
        })),
      );
    }),
  );
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  const user = userEvent.setup();
  render(
    <QueryClientProvider client={client}>
      <MCPServerVersionHistory serverId="server" />
    </QueryClientProvider>,
  );

  await user.click(await screen.findByRole("button", { name: "Load older versions" }));
  const oldest = await screen.findByRole("row", { name: /^1 updated/i });
  await user.click(within(oldest).getByRole("button", { name: "Rollback" }));
  await user.click(screen.getByRole("button", { name: "Confirm rollback" }));

  expect(await screen.findByRole("row", { name: /^102 rolled back/i })).toBeInTheDocument();
  expect(screen.getByRole("row", { name: /^2 updated/i })).toBeInTheDocument();
  expect(screen.getByRole("row", { name: /^1 updated/i })).toBeInTheDocument();
  expect(listRequests).toEqual([null, "2", null, "3"]);
});
