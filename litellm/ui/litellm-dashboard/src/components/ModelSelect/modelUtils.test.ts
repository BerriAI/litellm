import { describe, expect, it } from "vitest";
import { filterTeamModelsByOrganization, splitWildcardModels } from "./modelUtils";

describe("splitWildcardModels", () => {
  it("should return empty arrays when given empty array", () => {
    const result = splitWildcardModels([]);
    expect(result).toEqual({ wildcard: [], regular: [] });
  });

  it("should split models into wildcard and regular groups", () => {
    const models: string[] = ["gpt-4", "openai/*", "claude-3", "anthropic/*"];

    const result = splitWildcardModels(models);

    expect(result.wildcard).toHaveLength(2);
    expect(result.wildcard[0]).toBe("openai/*");
    expect(result.wildcard[1]).toBe("anthropic/*");

    expect(result.regular).toHaveLength(2);
    expect(result.regular[0]).toBe("gpt-4");
    expect(result.regular[1]).toBe("claude-3");
  });

  it("should return only wildcard models when all models are wildcard", () => {
    const models: string[] = ["openai/*", "anthropic/*"];

    const result = splitWildcardModels(models);

    expect(result.wildcard).toHaveLength(2);
    expect(result.regular).toHaveLength(0);
  });

  it("should return only regular models when no models are wildcard", () => {
    const models: string[] = ["gpt-4", "claude-3"];

    const result = splitWildcardModels(models);

    expect(result.wildcard).toHaveLength(0);
    expect(result.regular).toHaveLength(2);
  });

  it("should correctly identify wildcard models ending with /*", () => {
    const models: string[] = ["provider/*", "not-wildcard", "also-not/*/wildcard"];

    const result = splitWildcardModels(models);

    expect(result.wildcard).toHaveLength(1);
    expect(result.wildcard[0]).toBe("provider/*");
    expect(result.regular).toHaveLength(2);
  });
});

describe("filterTeamModelsByOrganization", () => {
  it("expands organization access groups to their member models while keeping the group name", () => {
    const allProxyModels = ["model-A", "model-B", "model-outside", "group-X", "group-Y"];
    const accessGroupMembers = new Map<string, ReadonlySet<string>>([
      ["group-X", new Set(["model-A", "model-B"])],
      ["group-Y", new Set(["model-outside"])],
    ]);

    expect(filterTeamModelsByOrganization(allProxyModels, ["group-X"], accessGroupMembers)).toEqual([
      "model-A",
      "model-B",
      "group-X",
    ]);
  });

  it("matches provider and prefix wildcard patterns without offering narrower unlisted wildcards", () => {
    const allProxyModels = [
      "openai/*",
      "openai/gpt-4*",
      "openai/gpt-4o",
      "openai/gpt-4.1",
      "openai/o1",
      "anthropic/claude-3",
      "model-outside",
    ];

    expect(filterTeamModelsByOrganization(allProxyModels, ["openai/*"])).toEqual([
      "openai/*",
      "openai/gpt-4o",
      "openai/gpt-4.1",
      "openai/o1",
    ]);

    expect(filterTeamModelsByOrganization(allProxyModels, ["openai/gpt-4.*"])).toEqual(["openai/gpt-4.1"]);
  });

  it("expands grouped wildcard deployments to wildcard-served models while excluding separately deployed models and narrower ungrouped wildcards", () => {
    const allProxyModels = [
      "openai/*",
      "openai/gpt-*",
      "openai/o1",
      "openai/gpt-4o",
      "openai/gpt-4o-separate",
      "openai/gpt-4o-grouped",
      "anthropic/claude-3",
      "group-openai",
    ];
    const accessGroupMembers = new Map<string, ReadonlySet<string>>([
      ["group-openai", new Set(["openai/*", "openai/gpt-4o-grouped"])],
    ]);
    const deployedModelNames = new Set(["openai/*", "openai/gpt-*", "openai/gpt-4o-separate", "openai/gpt-4o-grouped"]);

    expect(
      filterTeamModelsByOrganization(allProxyModels, ["group-openai"], accessGroupMembers, deployedModelNames),
    ).toEqual(["openai/o1", "openai/gpt-4o-grouped", "group-openai"]);
  });

  it("matches deployed wildcard routes with start-anchored router semantics when picking the winning route", () => {
    const allProxyModels = ["openai/gpt-4o-mini-2024", "openai/o1", "group-openai"];
    const accessGroupMembers = new Map<string, ReadonlySet<string>>([["group-openai", new Set(["openai/*"])]]);
    const deployedModelNames = new Set(["openai/*", "openai/*-mini"]);

    expect(
      filterTeamModelsByOrganization(allProxyModels, ["group-openai"], accessGroupMembers, deployedModelNames),
    ).toEqual(["openai/o1", "group-openai"]);
  });

  it("falls back to literal matching when access group members are unavailable or empty", () => {
    const allProxyModels = ["model-A", "group-X", "model-outside"];

    expect(filterTeamModelsByOrganization(allProxyModels, ["group-X"], undefined)).toEqual(["group-X"]);
    expect(
      filterTeamModelsByOrganization(allProxyModels, ["group-X"], new Map([["group-X", new Set<string>()]])),
    ).toEqual(["group-X"]);
  });

  it("escapes regex metacharacters in literal and wildcard patterns", () => {
    const allProxyModels = ["gpt-4.1", "gpt-4x1", "provider/model+v1", "provider/modelvv1"];

    expect(filterTeamModelsByOrganization(allProxyModels, ["gpt-4.1"])).toEqual(["gpt-4.1"]);
    expect(filterTeamModelsByOrganization(allProxyModels, ["provider/model+v*"])).toEqual(["provider/model+v1"]);
  });
});
