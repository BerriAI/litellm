import { render, screen, within } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import ClientUsageSplit from "./ClientUsageSplit";

vi.mock("@/lib/http/api", () => ({
  $api: {
    useQuery: () => ({
      isSuccess: true,
      data: {
        results: [
          { product: "antigravity", subscription: true, requests: 2, tokens: 500, spend: 0.01 },
          {
            product: "agy",
            subscription: false,
            authenticated_with_virtual_key: true,
            requests: 1,
            tokens: 100,
            spend: 0.02,
          },
          {
            product: "codex_cli_rs",
            subscription: false,
            authenticated_with_virtual_key: true,
            requests: 3,
            tokens: 300,
            spend: 0.03,
          },
          { product: "", subscription: false, requests: 4, tokens: 400, spend: 0.04 },
          { product: "agy", subscription: true, requests: 1, tokens: 50, spend: null },
        ],
      },
    }),
  },
}));

describe("ClientUsageSplit", () => {
  it("shows both modes per client and includes unidentified requests in the all-clients total", () => {
    render(<ClientUsageSplit start={new Date(2026, 11, 3)} end={new Date(2026, 11, 4)} />);

    expect(screen.getByRole("columnheader", { name: "Subscription (estimated spend)" })).toBeInTheDocument();
    expect(screen.getByRole("columnheader", { name: "API key" })).toBeInTheDocument();
    expect(screen.getByRole("columnheader", { name: "Gateway" })).toBeInTheDocument();
    const antigravity = screen.getByRole("row", { name: /Antigravity/ });
    expect(
      within(antigravity).getByRole("cell", { name: "3 requests · 550 tokens · Unknown, no price mapping" }),
    ).toBeInTheDocument();
    expect(within(antigravity).getByRole("cell", { name: "1 requests · 100 tokens · $0.02" })).toBeInTheDocument();
    const total = screen.getByRole("row", { name: /All clients/ });
    expect(
      within(total).getByRole("cell", { name: "3 requests · 550 tokens · Unknown, no price mapping" }),
    ).toBeInTheDocument();
    expect(within(total).getByRole("cell", { name: "4 requests · 400 tokens · $0.05" })).toBeInTheDocument();
    expect(within(total).getByRole("cell", { name: "4 requests · 400 tokens · $0.04" })).toBeInTheDocument();
    expect(screen.getByRole("rowheader", { name: "Codex" })).toBeInTheDocument();
    expect(screen.getByRole("rowheader", { name: "Unknown client" })).toBeInTheDocument();
  });
});
