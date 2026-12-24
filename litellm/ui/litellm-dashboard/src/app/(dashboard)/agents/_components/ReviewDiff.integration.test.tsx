import { screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { z } from "zod";
import { renderWithProviders } from "@/../tests/test-utils";
import { ReviewDiff, reviewDiff } from "./ReviewDiff";

const emptyDiff: z.infer<typeof reviewDiff> = {
  changed_public_fields: {},
  destinations: {},
  header_names: {},
  protected_changes: [],
};

const renderDiff = (changes: Partial<z.infer<typeof reviewDiff>>) =>
  renderWithProviders(<ReviewDiff diff={{ ...emptyDiff, ...changes }} />);

const shownValues = () => screen.queryAllByText(() => true, { selector: "pre" }).map((pre) => pre.textContent);

const setting = (path: string, oldJson: string | null, proposedJson: string | null) => ({
  changed_public_fields: { [path]: { old_json: oldJson, proposed_json: proposedJson } },
});

describe("ReviewDiff", () => {
  it.each([
    ["an added setting", null, '"new text"', ["Not set", '"new text"']],
    ["a removed setting", '"old text"', null, ['"old text"', "Not set"]],
    ["a changed setting", '"old text"', '"new text"', ['"old text"', '"new text"']],
  ])("shows %s before and after", (_, oldJson, proposedJson, expected) => {
    renderDiff(setting("agent_card_params.description", oldJson, proposedJson));

    expect(screen.getByText("agent_card_params.description")).toBeInTheDocument();
    expect(screen.getByText("Before")).toBeInTheDocument();
    expect(screen.getByText("Proposed")).toBeInTheDocument();
    expect(shownValues()).toEqual(expected);
  });

  it.each([
    ["added", "Added"],
    ["removed", "Removed"],
    ["modified", "Changed"],
  ] as const)("names a hidden value that was %s without showing any value", (change, label) => {
    renderDiff({ protected_changes: [{ path: "litellm_params.api_key", change }] });

    expect(screen.getByRole("paragraph")).toHaveTextContent(`litellm_params.api_key · ${label}`);
    expect(shownValues()).toEqual([]);
    expect(screen.queryByText("No protected values changed.")).not.toBeInTheDocument();
  });

  it("shows nested destination and header name changes in full", () => {
    const destination = { old: { url: "https://old.example", options: { regions: ["a"] } }, proposed: null };
    const headers = { added: ["x-trace"], removed: [], changed: ["x-team"] };

    renderDiff({
      destinations: { url: { ...destination, changed: true } },
      header_names: { static_headers: headers },
    });

    expect(screen.getByRole("heading", { name: "Destination · url" })).toBeInTheDocument();
    expect(screen.getByText("Before")).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: "Header names · static_headers" })).toBeInTheDocument();
    expect(shownValues().slice(0, 2)).toEqual([JSON.stringify(destination.old, null, 2), "Not set"]);
    expect(JSON.parse(shownValues()[2] ?? "")).toEqual(headers);
  });

  it("says in one line that a destination stays as it is", () => {
    const url = "https://example.com/catalog";

    renderDiff({ destinations: { url: { old: url, proposed: url, changed: false } } });

    expect(screen.getByText(`Not changed: "${url}"`)).toBeInTheDocument();
    expect(shownValues()).toEqual([]);
  });

  it("leaves out a header group with no added, removed or changed names", () => {
    renderDiff({ header_names: { static_headers: { added: [], removed: [] } } });

    expect(screen.queryByRole("heading", { name: /Header names/ })).not.toBeInTheDocument();
  });

  it("says no protected values changed when the diff is empty", () => {
    renderDiff({});

    expect(screen.getAllByRole("heading").map((heading) => heading.textContent)).toEqual([
      "What would change",
      "Protected values",
    ]);
    expect(screen.getByText("No protected values changed.")).toBeInTheDocument();
    expect(shownValues()).toEqual([]);
  });

  it("shows long text and markup as plain text", () => {
    const markup = '<img src="x" onerror="alert(1)"><script>alert(2)</script>';
    const long = `${"a".repeat(5000)}\n\u202e\u0000 智能体 {{version}}`;

    renderDiff({
      ...setting(markup, markup, long),
      destinations: { [markup]: { old: markup, proposed: long, changed: true } },
      protected_changes: [{ path: `headers.${markup}`, change: "added" }],
    });

    expect(shownValues().slice(0, 4)).toEqual([markup, long, JSON.stringify(markup), JSON.stringify(long)]);
    expect(screen.getByText(markup, { selector: "code" })).toBeInTheDocument();
    expect(screen.getByText(`headers.${markup}`)).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: `Destination · ${markup}` })).toBeInTheDocument();
    expect(screen.queryByRole("img")).not.toBeInTheDocument();
  });
});

describe("reviewDiff", () => {
  it("accepts an empty diff and rejects an unknown kind of protected change", () => {
    expect(reviewDiff.safeParse(emptyDiff).success).toBe(true);
    expect(reviewDiff.safeParse({ ...emptyDiff, protected_changes: [{ path: "a", change: "renamed" }] }).success).toBe(
      false,
    );
  });
});
