import { fireEvent, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import Memory from "./page";
import { renderWithProviders, testQueryClient } from "../../../../tests/test-utils";

const { useAuthorizedMock } = vi.hoisted(() => ({ useAuthorizedMock: vi.fn() }));

vi.mock("@/app/(dashboard)/hooks/useAuthorized", () => ({
  default: useAuthorizedMock,
}));

const fetchMock = vi.fn();

const requestedUrls = () => fetchMock.mock.calls.map(([url]) => String(url));

const renderAs = (userRole: string) => {
  useAuthorizedMock.mockReturnValue({ accessToken: "sk-test", userId: "u1", userRole });
  return renderWithProviders(<Memory />);
};

// `/v1/memory` scopes rows per caller in the handler, but the route gate keeps
// it proxy-admin-only, so a non-admin deep-linking to /ui/memory gets a 401.
describe("Memory page access by role", () => {
  beforeEach(() => {
    testQueryClient.clear();
    vi.clearAllMocks();
    fetchMock.mockResolvedValue({
      ok: true,
      status: 200,
      statusText: "OK",
      text: async () => "",
      json: async () => ({ memories: [], total: 0 }),
    });
    vi.stubGlobal("fetch", fetchMock);
  });

  it("shows how to enable the beta while legacy memory remains available", async () => {
    fetchMock.mockImplementation(async (input: Request | string) => {
      const path = typeof input === "string" ? input : input.url;
      return Response.json(path.endsWith("/memory/settings") ? { enabled: false } : { memories: [], total: 0 });
    });
    renderAs("Admin");
    expect(await screen.findByText(/beta_memory_features_enabled/)).toHaveTextContent(/agent memory/i);
    expect(screen.getByText(/For semantic search/)).toHaveTextContent("memory_embedding_model");
    expect(screen.getByRole("link", { name: "Share feedback on GitHub" })).toHaveAttribute(
      "href",
      "https://github.com/BerriAI/litellm/discussions/60052",
    );
  });

  it.each([
    [{}, "Keyword search", "No embedding model or S3 bucket is required."],
    [{ embedding_model: "memory-embeddings" }, "memory-embeddings", "PostgreSQL"],
    [
      { embedding_model: "memory-embeddings", s3_vector_index: "example-memory-vectors:facts" },
      "memory-embeddings",
      "example-memory-vectors:facts",
    ],
  ] as const)("shows the configured MCP storage for %j", async (settings, model, storage) => {
    fetchMock.mockImplementation(async (input: Request | string) => {
      const path = typeof input === "string" ? input : input.url;
      return Response.json(
        path.endsWith("/memory/settings") ? { enabled: true, ...settings } : { memories: [], total: 0 },
      );
    });
    renderAs("Admin");
    fireEvent.click(await screen.findByRole("button", { name: "Memory settings" }));
    const dialog = await screen.findByRole("dialog");
    expect(dialog).toHaveTextContent(model);
    expect(dialog).toHaveTextContent(storage);
    expect(dialog).toHaveTextContent("PostgreSQL");
  });

  it("lists memory entries for an admin", async () => {
    renderAs("Admin");

    await waitFor(() => expect(requestedUrls().some((url) => url.includes("/v1/memory"))).toBe(true));
  });

  it.each(["Internal User", "Internal Viewer", "Org Admin", "Unknown Role"])(
    "renders the admin-only notice and fires no memory request for %s",
    async (userRole) => {
      renderAs(userRole);

      expect(await screen.findByText("Memory is only available to admin users.")).toBeInTheDocument();
      await waitFor(() => expect(requestedUrls().filter((url) => url.includes("/v1/memory"))).toEqual([]));
    },
  );
});
