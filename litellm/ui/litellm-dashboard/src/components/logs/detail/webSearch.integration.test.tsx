import { render, screen } from "@testing-library/react";
import { expect, it } from "vitest";
import { PrettyMessagesView } from "./PrettyMessagesView";

it("shows the search, its returned sources, and the answer's citations separately", () => {
  const response = {
    output: [
      {
        type: "web_search_call",
        id: "ws_1",
        status: "completed",
        action: { type: "search", query: "Python releases", sources: [{ type: "url", url: "https://python.org/" }] },
      },
      {
        type: "message",
        content: [
          {
            type: "output_text",
            text: "Release notes",
            annotations: [{ type: "url_citation", title: "Downloads", url: "https://python.org/downloads/" }],
          },
        ],
      },
    ],
  };

  render(<PrettyMessagesView request={{ input: "Search" }} response={response} />);

  expect(screen.getByText("web_search")).toBeInTheDocument();
  expect(screen.getByText(/Python releases/)).toBeInTheDocument();
  expect(screen.getByText(/completed/)).toBeInTheDocument();
  expect(screen.getByText(/https:\/\/python.org\//, { exact: false, selector: "pre" })).toHaveTextContent(
    '"https://python.org/"',
  );
  expect(screen.getByText(/Downloads/)).toHaveTextContent("https://python.org/downloads/");
  expect(screen.getByText("Release notes")).toBeInTheDocument();
});

it("keeps a search-only response visible even when the provider omits sources", () => {
  const response = {
    output: [{ type: "web_search_call", status: "failed", action: { type: "open_page", url: "https://example.org" } }],
  };

  render(<PrettyMessagesView request={{ input: "Open the page" }} response={response} />);

  expect(screen.getByText(/open_page/)).toBeInTheDocument();
  expect(screen.getByText(/https:\/\/example.org/)).toBeInTheDocument();
  expect(screen.getByText(/failed/)).toBeInTheDocument();
  expect(screen.queryByText(/sources/i)).not.toBeInTheDocument();
});
