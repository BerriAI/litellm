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
    ["an added setting", null, '"new text"', ["-No value", "new text"]],
    ["a setting typed as Not set", null, '"Not set"', ["-No value", "Not set"]],
    ["a removed setting", '"old text"', null, ["old text", "-No value"]],
    ["a changed setting", '"old text"', '"new text"', ["old text", "new text"]],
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

    expect(screen.getByRole("paragraph")).toHaveTextContent(`litellm_params.api_key ${label}`);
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

    expect(screen.getByRole("heading", { name: "Destination" })).toBeInTheDocument();
    expect(screen.getByText("Before")).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: "Header names" })).toBeInTheDocument();
    expect(shownValues().slice(0, 2)).toEqual([JSON.stringify(destination.old, null, 2), "-No value"]);
    expect(JSON.parse(shownValues()[2] ?? "")).toEqual(headers);
  });

  it.each(['"0.02"', '"true"', '" padded "', '""', '"-"'])(
    "keeps the quotes on %s, which reads as something else without them",
    (json) => {
      renderDiff(setting("litellm_params.model", json, json));

      expect(shownValues()).toEqual([json, json]);
    },
  );

  it.each([
    ["a zero-width space", "gpt\u200b-5", '"gpt\\u200b-5"'],
    ["text made only of one", "\u200b", '"\\u200b"'],
    ["a change of text direction", "a\u202eb", '"a\\u202eb"'],
    ["a no-break space", "a\u00a0b", '"a\\u00a0b"'],
    ["a combining joiner", "a\u034fb", '"a\\u034fb"'],
    ["a blank Korean letter", "\u3164", '"\\u3164"'],
    ["a blank braille pattern", "\u2800", '"\\u2800"'],
    ["a style selector without an emoji", "gpt-5\ufe0f", '"gpt-5\\ufe0f"'],
    ["a character outside the basic plane", "a\u{e0041}b", '"a\\udb40\\udc41b"'],
  ])("shows %s as its code, in a setting and inside a list", (_, text, shown) => {
    renderDiff({
      changed_public_fields: {
        "litellm_params.model": { old_json: JSON.stringify(text), proposed_json: JSON.stringify([text]) },
      },
    });

    expect(shownValues()).toEqual([shown, `[${shown}]`]);
  });

  it("shows text in other languages, with accents, emoji or on several lines as it is", () => {
    const text = "Résumé ❤\ufe0f 履歴書\nسيرة ذاتية";

    renderDiff(setting("agent_card_params.description", null, JSON.stringify(text)));

    expect(shownValues()).toEqual(["-No value", text]);
  });

  it("says in one line that a destination stays as it is", () => {
    const url = "https://example.com/catalog";

    renderDiff({ destinations: { url: { old: url, proposed: url, changed: false } } });

    expect(screen.getByText(`Not changed: ${url}`)).toBeInTheDocument();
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
    const shown = long.replace("\u202e\u0000", "\\u202e\\u0000");

    renderDiff({
      ...setting(markup, markup, long),
      destinations: { [markup]: { old: markup, proposed: long, changed: true } },
      protected_changes: [{ path: `headers.${markup}`, change: "added" }],
    });

    expect(shownValues().slice(0, 4)).toEqual([markup, shown, markup, `"${shown.replace("\n", "\\n")}"`]);
    expect(screen.getByText(`headers.${markup}`)).toBeInTheDocument();
    expect(screen.getAllByText(markup, { selector: "code" })).toHaveLength(2);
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
