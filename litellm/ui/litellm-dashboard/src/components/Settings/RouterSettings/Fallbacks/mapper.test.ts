import { describe, expect, it } from "vitest";
import {
  appendFallbacks,
  fallbackTargetsByGroupId,
  fromFallbackGroups,
  replaceFallbacks,
  toEditFallbackGroup,
  toFallbackGroups,
} from "./mapper";

describe("fallback replacement lists", () => {
  it("appends groups in draft order without merging an existing primary", () => {
    const existing = [{ primary: ["original"] }, { unrelated: ["backup"] }];

    expect(
      appendFallbacks(existing, {
        groups: [
          { id: "1", primaryModel: "primary", fallbackModels: ["second", "first"] },
          { id: "2", primaryModel: "new", fallbackModels: ["backup"] },
        ],
      }),
    ).toEqual([...existing, { primary: ["second", "first"] }, { new: ["backup"] }]);
  });

  it("replaces the selected key without removing other keys or inserting a missing primary", () => {
    const group = { id: "edit", primaryModel: "primary", fallbackModels: ["new"] };

    expect(replaceFallbacks([{ primary: ["old"], sibling: ["keep"] }, { primary: ["other"] }], { group })).toEqual([
      { primary: ["new"], sibling: ["keep"] },
      { primary: ["new"] },
    ]);
    expect(replaceFallbacks([], { group })).toEqual([]);
  });

  it("keeps the overrides of dict targets that survive an edit", () => {
    const dictTarget = { model: "tuned", reasoning_effort: "none" };
    const existing = [{ primary: [dictTarget, "plain", "removed"] }];

    expect(toEditFallbackGroup(existing[0]).fallbackModels).toEqual(["tuned", "plain", "removed"]);
    expect(
      replaceFallbacks(existing, {
        group: { id: "edit", primaryModel: "primary", fallbackModels: ["added", "tuned"] },
      }),
    ).toEqual([{ primary: ["added", dictTarget] }]);
  });

  it("keeps each target's own overrides when one chain repeats a model", () => {
    const low = { model: "tuned", reasoning_effort: "low" };
    const high = { model: "tuned", reasoning_effort: "high" };
    const existing = [{ primary: ["tuned", low, high] }];
    const group = toEditFallbackGroup(existing[0]);

    expect(replaceFallbacks(existing, { group: { ...group, primaryModel: "primary" } })).toEqual(existing);
    expect(
      replaceFallbacks(existing, {
        group: { id: "edit", primaryModel: "primary", fallbackModels: ["tuned", "tuned"] },
      }),
    ).toEqual([{ primary: ["tuned", low] }]);
  });

  it("keeps a group's dict targets when its primary model is renamed", () => {
    const dictTarget = { model: "tuned", reasoning_effort: "none" };
    const stored = [{ "primary-a": [dictTarget, "plain"] }, { other: ["backup"] }];
    const [first, second] = toFallbackGroups(stored);

    expect(first.fallbackModels).toEqual(["tuned", "plain"]);
    expect(
      fromFallbackGroups([{ ...first, primaryModel: "primary-b" }, second], fallbackTargetsByGroupId(stored)),
    ).toEqual([{ "primary-b": [dictTarget, "plain"] }, { other: ["backup"] }]);
  });

  it("does not hand a removed group's overrides to the groups that remain", () => {
    const stored = [{ first: [{ model: "tuned", reasoning_effort: "none" }] }, { second: ["tuned"] }];
    const [, second] = toFallbackGroups(stored);

    expect(fromFallbackGroups([second], fallbackTargetsByGroupId(stored))).toEqual([{ second: ["tuned"] }]);
  });
});
