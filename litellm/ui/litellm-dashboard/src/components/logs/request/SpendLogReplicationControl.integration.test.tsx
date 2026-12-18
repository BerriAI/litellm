import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, expect, it, vi } from "vitest";
import SpendLogReplicationControl from "./SpendLogReplicationControl";

afterEach(() => {
  vi.unstubAllGlobals();
});

function renderControl(readOnly: boolean) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  render(
    <QueryClientProvider client={client}>
      <SpendLogReplicationControl readOnly={readOnly} />
    </QueryClientProvider>,
  );
  return screen.findByRole("switch", { name: "Capture local request log metadata for replication" });
}

it("pauses and resumes the regional capture state", async () => {
  let enabled = true;
  const updates: unknown[] = [];
  vi.stubGlobal("fetch", async (request: Request) => {
    expect(new URL(request.url).pathname).toBe("/spend/logs/replication");
    if (request.method === "PATCH") {
      updates.push(await request.json());
      enabled = updates.length === 2;
    }
    return Response.json({ region: "us", enabled });
  });
  const user = userEvent.setup();
  const control = await renderControl(false);
  expect(control).toBeChecked();

  await user.click(control);
  await waitFor(() => expect(control).not.toBeChecked());
  await user.click(control);
  await waitFor(() => expect(control).toBeChecked());
  expect(updates).toEqual([{ enabled: false }, { enabled: true }]);
});

it("shows the capture state without permitting a read-only admin to change it", async () => {
  const fetch = vi.fn(async () => Response.json({ region: "us", enabled: true }));
  vi.stubGlobal("fetch", fetch);
  const control = await renderControl(true);
  expect(control).toBeChecked();
  expect(control).toHaveAttribute("aria-disabled", "true");
  await userEvent.click(control);
  expect(fetch).toHaveBeenCalledTimes(1);
});
