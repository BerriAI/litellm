import { describe, expect, it } from "vitest";
import type { PluginSource } from "./types";
import {
  formatInstallCommand,
  validatePluginName,
  getSourceDisplayText,
  getSourceLink,
  getManagedSkillArchivePath,
  getCategoryBadgeColor,
  isValidSemanticVersion,
  isValidEmail,
  isValidUrl,
  parseKeywords,
  parseSkillSource,
  isValidSubPath,
  isValidSha256,
  buildMarketplaceSettingsSnippet,
} from "./helpers";

describe.each(["legacy", "neutral"])("getManagedSkillArchivePath %s", (format) => {
  const base = "https://proxy.example.com";
  const digest = "a".repeat(64);
  const path =
    format === "legacy" ? `/claude-code/plugins/my-skill/archive/${digest}.zip` : "/skill-hub/skills/my-skill/archive";
  const source = {
    source: "archive" as const,
    url: `${base}${path}`,
    sha256: format === "legacy" ? digest : undefined,
  };
  const identify = (overrides: Partial<PluginSource> = {}, name = "my-skill") =>
    getManagedSkillArchivePath(name, { ...source, ...overrides }, base);

  it("recognizes only the gateway archive, including a mounted gateway", () => {
    expect(identify()).toBe(path);
    const mounted = { ...source, url: `${base}/gateway${path}` };
    expect(getManagedSkillArchivePath("my-skill", mounted, "/gateway", base)).toBe(path);
  });

  it.each([
    `https://other.example.com${path}`,
    `http://proxy.example.com${path}`,
    `https://proxy.example.com:8443${path}`,
    `https://user@proxy.example.com${path}`,
    `${base}/other${path}`,
    `${base}${path}?redirect=other`,
    `${base}${path}#fragment`,
    `${base}${path.replace("my-skill", "another-skill")}`,
    ...(format === "legacy" ? [`${base}${path.replace(digest, "b".repeat(64))}`] : []),
  ])("rejects a different credential recipient or archive: %s", (url) => {
    expect(identify({ url })).toBeNull();
  });

  it("requires an archive type, safe skill name and full SHA256 digest", () => {
    expect(identify({ source: "url" })).toBeNull();
    expect(identify({}, "../my-skill")).toBeNull();
    if (format !== "legacy") return;
    expect(identify({ sha256: undefined })).toBeNull();
    expect(identify({ sha256: "short" })).toBeNull();
  });
});

describe("buildMarketplaceSettingsSnippet", () => {
  it("sends the key placeholder as a bearer header when the proxy requires a key", () => {
    expect(JSON.parse(buildMarketplaceSettingsSnippet("https://proxy.example.com", true, "litellm"))).toEqual({
      extraKnownMarketplaces: {
        litellm: {
          source: {
            source: "url",
            url: "https://proxy.example.com/claude-code/marketplace.json",
            headers: { Authorization: "Bearer <your-litellm-key>" },
          },
        },
      },
    });
  });

  it("nests the url under a source object so Claude Code accepts the marketplace", () => {
    expect(JSON.parse(buildMarketplaceSettingsSnippet("https://proxy.example.com", false, "litellm"))).toEqual({
      extraKnownMarketplaces: {
        litellm: {
          source: {
            source: "url",
            url: "https://proxy.example.com/claude-code/marketplace.json",
          },
        },
      },
    });
  });

  it("registers the marketplace under the name the proxy reports", () => {
    expect(JSON.parse(buildMarketplaceSettingsSnippet("https://proxy.example.com", false, "acme-internal"))).toEqual({
      extraKnownMarketplaces: {
        "acme-internal": {
          source: {
            source: "url",
            url: "https://proxy.example.com/claude-code/marketplace.json",
          },
        },
      },
    });
  });
});

describe("formatInstallCommand", () => {
  it("produces a /plugin install command scoped to the given marketplace", () => {
    expect(formatInstallCommand({ name: "my-plugin" }, "litellm")).toBe("/plugin install my-plugin@litellm");
    expect(formatInstallCommand({ name: "my-plugin" }, "acme-internal")).toBe(
      "/plugin install my-plugin@acme-internal",
    );
  });

  it("uses the plugin name as the identifier", () => {
    expect(formatInstallCommand({ name: "code-review" }, "litellm")).toBe("/plugin install code-review@litellm");
  });
});

describe("validatePluginName", () => {
  it("accepts valid kebab-case names", () => {
    expect(validatePluginName("my-plugin")).toBe(true);
    expect(validatePluginName("plugin123")).toBe(true);
    expect(validatePluginName("a-b-c")).toBe(true);
  });

  it("rejects names with uppercase", () => {
    expect(validatePluginName("MyPlugin")).toBe(false);
  });

  it("rejects names with spaces", () => {
    expect(validatePluginName("my plugin")).toBe(false);
  });

  it("rejects empty/whitespace names", () => {
    expect(validatePluginName("")).toBe(false);
    expect(validatePluginName("  ")).toBe(false);
  });

  it("rejects names with special characters", () => {
    expect(validatePluginName("my_plugin")).toBe(false);
    expect(validatePluginName("my.plugin")).toBe(false);
  });
});

describe("getSourceDisplayText", () => {
  it("shows github repo", () => {
    expect(getSourceDisplayText({ source: "github", repo: "org/repo" })).toBe("GitHub: org/repo");
  });

  it("shows url", () => {
    expect(getSourceDisplayText({ source: "url", url: "https://example.com" })).toBe("https://example.com");
  });

  it("shows git-subdir as url @ path for a github subdir", () => {
    expect(getSourceDisplayText({ source: "git-subdir", url: "https://github.com/org/repo", path: "plugins/x" })).toBe(
      "https://github.com/org/repo @ plugins/x",
    );
  });

  it("shows git-subdir as url @ path for a gitlab subdir", () => {
    expect(getSourceDisplayText({ source: "git-subdir", url: "https://gitlab.com/org/repo", path: "sub/dir" })).toBe(
      "https://gitlab.com/org/repo @ sub/dir",
    );
  });

  it("shows the archive url for an archive source", () => {
    expect(getSourceDisplayText({ source: "archive", url: "https://bucket.s3.amazonaws.com/skill.zip" })).toBe(
      "https://bucket.s3.amazonaws.com/skill.zip",
    );
  });

  it("returns unknown for missing data", () => {
    expect(getSourceDisplayText({ source: "github" })).toBe("Unknown source");
  });
});

describe("getSourceLink", () => {
  it("returns github link for github source", () => {
    expect(getSourceLink({ source: "github", repo: "org/repo" })).toBe("https://github.com/org/repo");
    expect(getSourceLink({ source: "github", repo: "org/repo.git", ref: "v2.0" })).toBe(
      "https://github.com/org/repo/tree/v2.0",
    );
  });

  it.each([
    "https://example.com",
    "https://git.internal.example/team/repo.git",
    "https://dev.azure.com/team/project/_git/repo",
    "https://github.com/org/repo/tree/release/plugins/example",
    "https://gitlab.com/team/repo/-/tree/release/plugins/example",
  ])("returns url for an unknown forge or existing browser source %s", (url) => {
    const source = { source: "url", url, ref: "release", path: "plugins/example" };
    expect(getSourceLink(source)).toBe(url);
  });

  it("returns the repo url for a github git-subdir source", () => {
    expect(getSourceLink({ source: "git-subdir", url: "https://github.com/org/repo.git", path: "plugins/x" })).toBe(
      "https://github.com/org/repo",
    );
  });

  it("returns the repo url for a gitlab git-subdir source", () => {
    expect(getSourceLink({ source: "git-subdir", url: "https://gitlab.com/org/repo.git/", path: "sub/dir" })).toBe(
      "https://gitlab.com/org/repo",
    );
  });

  it.each([
    ["github.com/org/repo", "tree"],
    ["gitlab.com/team/nested/repo", "-/tree"],
  ])("links branches and commits at %s", (repo, route) => {
    const root = `https://${repo}`;
    const sha = "abcde12345".repeat(4);
    const source = { source: "git-subdir", url: `${root}.git/`, path: "plugins/example" };
    expect(getSourceLink({ ...source, ref: "release/2" })).toBe(`${root}/${route}/release%2F2/plugins/example`);
    expect(getSourceLink({ ...source, ref: "release/2", sha })).toBe(`${root}/${route}/${sha}/plugins/example`);
  });

  it("returns the archive url for an archive source", () => {
    expect(getSourceLink({ source: "archive", url: "https://bucket.s3.amazonaws.com/skill.zip" })).toBe(
      "https://bucket.s3.amazonaws.com/skill.zip",
    );
    const url = "https://gitlab.com/team/repo/-/archive/release/repo.zip?download=1";
    expect(getSourceLink({ source: "archive", url })).toBe(url);
  });

  it("returns null when no repo or url", () => {
    expect(getSourceLink({ source: "github" })).toBeNull();
  });

  it("keeps http and upper-case https urls registered through the api clickable", () => {
    expect(getSourceLink({ source: "url", url: "http://git.internal.example/org/repo" })).toBe(
      "http://git.internal.example/org/repo",
    );
    expect(getSourceLink({ source: "git-subdir", url: "HTTPS://gitlab.com/org/repo", path: "sub/dir" })).toBe(
      "https://gitlab.com/org/repo",
    );
  });

  it("returns null for an ssh clone url, which is not browsable", () => {
    expect(getSourceLink({ source: "url", url: "git@ghe.example.com:org/repo.git" })).toBeNull();
    expect(getSourceLink({ source: "url", url: "ssh://git@ghe.example.com/org/repo.git" })).toBeNull();
  });
});

describe("getCategoryBadgeColor", () => {
  it("returns blue for development categories", () => {
    expect(getCategoryBadgeColor("Development")).toBe("blue");
    expect(getCategoryBadgeColor("dev-tools")).toBe("blue");
  });

  it("returns green for productivity categories", () => {
    expect(getCategoryBadgeColor("Productivity")).toBe("green");
    expect(getCategoryBadgeColor("Workflow")).toBe("green");
  });

  it("returns purple for learning categories", () => {
    expect(getCategoryBadgeColor("Learning")).toBe("purple");
    expect(getCategoryBadgeColor("Education")).toBe("purple");
  });

  it("returns red for security categories", () => {
    expect(getCategoryBadgeColor("Security")).toBe("red");
    expect(getCategoryBadgeColor("Safety")).toBe("red");
  });

  it("returns orange for data categories", () => {
    expect(getCategoryBadgeColor("Data")).toBe("orange");
    expect(getCategoryBadgeColor("Analytics")).toBe("orange");
  });

  it("returns yellow for integration categories", () => {
    expect(getCategoryBadgeColor("Integration")).toBe("yellow");
    expect(getCategoryBadgeColor("API")).toBe("yellow");
  });

  it("returns gray for unknown or undefined categories", () => {
    expect(getCategoryBadgeColor("Unknown")).toBe("gray");
    expect(getCategoryBadgeColor(undefined)).toBe("gray");
  });
});

describe("isValidSemanticVersion", () => {
  it("accepts valid semver", () => {
    expect(isValidSemanticVersion("1.0.0")).toBe(true);
    expect(isValidSemanticVersion("0.1.0-alpha")).toBe(true);
    expect(isValidSemanticVersion("2.3.4+build.1")).toBe(true);
  });

  it("rejects invalid semver", () => {
    expect(isValidSemanticVersion("1.0")).toBe(false);
    expect(isValidSemanticVersion("abc")).toBe(false);
  });

  it("returns true for undefined (optional)", () => {
    expect(isValidSemanticVersion(undefined)).toBe(true);
  });
});

describe("isValidEmail", () => {
  it("accepts valid emails", () => {
    expect(isValidEmail("user@example.com")).toBe(true);
  });

  it("rejects invalid emails", () => {
    expect(isValidEmail("not-an-email")).toBe(false);
    expect(isValidEmail("@example.com")).toBe(false);
  });

  it("returns true for undefined (optional)", () => {
    expect(isValidEmail(undefined)).toBe(true);
  });
});

describe("isValidUrl", () => {
  it("accepts valid urls", () => {
    expect(isValidUrl("https://example.com")).toBe(true);
    expect(isValidUrl("http://localhost:3000")).toBe(true);
  });

  it("rejects invalid urls", () => {
    expect(isValidUrl("not a url")).toBe(false);
  });

  it("returns true for undefined (optional)", () => {
    expect(isValidUrl(undefined)).toBe(true);
  });
});

describe("isValidSha256", () => {
  it("accepts an empty digest and a 64-character hex digest in either case", () => {
    expect(isValidSha256("")).toBe(true);
    expect(isValidSha256("a".repeat(64))).toBe(true);
    expect(isValidSha256(" " + "ABCDEF0123456789".repeat(4) + " ")).toBe(true);
  });

  it("rejects wrong length and non-hex digests", () => {
    expect(isValidSha256("a".repeat(63))).toBe(false);
    expect(isValidSha256("a".repeat(65))).toBe(false);
    expect(isValidSha256("g".repeat(64))).toBe(false);
  });
});

describe("parseKeywords", () => {
  it("splits comma-separated keywords", () => {
    expect(parseKeywords("a, b, c")).toEqual(["a", "b", "c"]);
  });

  it("trims whitespace", () => {
    expect(parseKeywords("  foo ,  bar  ")).toEqual(["foo", "bar"]);
  });

  it("filters empty entries", () => {
    expect(parseKeywords("a,,b,")).toEqual(["a", "b"]);
  });

  it("returns empty array for empty string", () => {
    expect(parseKeywords("")).toEqual([]);
    expect(parseKeywords("  ")).toEqual([]);
  });
});

describe("parseSkillSource", () => {
  const githubRefSource = { source: "git-subdir", url: "https://github.com/org/repo", ref: "main" };

  it("parses a plain github repo", () => {
    expect(parseSkillSource("github.com/org/repo")?.parsed).toEqual({ source: "github", repo: "org/repo" });
  });

  it("strips a .git suffix from the github repo shorthand", () => {
    expect(parseSkillSource("https://github.com/org/repo.git")?.parsed).toEqual({
      source: "github",
      repo: "org/repo",
    });
  });

  it("parses a github tree URL into a git-subdir", () => {
    expect(parseSkillSource("github.com/org/repo/tree/main/plugins/x")?.parsed).toEqual({
      ...githubRefSource,
      path: "plugins/x",
    });
  });

  it("drops a trailing file segment from a github blob URL", () => {
    expect(parseSkillSource("github.com/org/repo/blob/main/x/SKILL.md")?.parsed).toEqual({
      ...githubRefSource,
      path: "x",
    });
  });

  it("combines a github repo with an explicit subfolder", () => {
    expect(parseSkillSource("github.com/org/repo", "plugins/x")?.parsed).toEqual({
      source: "git-subdir",
      url: "https://github.com/org/repo",
      path: "plugins/x",
    });
  });

  it.each(["gitlab.com", "www.gitlab.com", "www.gitlab.com:8443"])("treats a %s repo as a raw url source", (host) => {
    expect(parseSkillSource(`${host}/org/repo`)?.parsed).toEqual({
      source: "url",
      url: `https://${host}/org/repo`,
    });
  });

  it("keeps the .git suffix on raw urls", () => {
    expect(parseSkillSource("https://gitlab.com/org/repo.git")?.parsed).toEqual({
      source: "url",
      url: "https://gitlab.com/org/repo.git",
    });
  });

  it("combines a gitlab repo with an explicit subfolder", () => {
    expect(parseSkillSource("gitlab.com/org/repo", "plugins/x")?.parsed).toEqual({
      source: "git-subdir",
      url: "https://gitlab.com/org/repo",
      path: "plugins/x",
    });
  });

  it.each([
    "https://git.acme.com/team/repo",
    "https://dev.azure.com/org/project/_git/repo",
    "https://git.example.test/team/repo/-/tree/main",
    "https://www.gitlab.com.example.test/team/repo/-/tree/main",
  ])("combines a self-hosted host %s with an explicit subfolder", (url) => {
    expect(parseSkillSource(url, "sub/dir")?.parsed).toEqual({
      source: "git-subdir",
      url,
      path: "sub/dir",
    });
    expect(parseSkillSource(url, "sub/dir", "release/v2")?.parsed).toMatchObject({ url, ref: "release/v2" });
  });

  it("lets a github URL-encoded subdir win over an also-provided subfolder", () => {
    expect(parseSkillSource("github.com/org/repo/tree/main/plugins/x", "ignored/path")?.parsed).toEqual({
      ...githubRefSource,
      path: "plugins/x",
    });
  });

  it("rejects traversal, absolute, and double-slash subfolders", () => {
    expect(parseSkillSource("gitlab.com/org/repo", "../etc")).toBeNull();
    expect(parseSkillSource("gitlab.com/org/repo", "/abs")).toBeNull();
    expect(parseSkillSource("gitlab.com/org/repo", "a//b")).toBeNull();
  });

  it("keeps an scp-style ssh clone url so private hosts authenticate with the user's key", () => {
    expect(parseSkillSource("git@ghe.example.com:org/repo.git")?.parsed).toEqual({
      source: "url",
      url: "git@ghe.example.com:org/repo.git",
    });
    expect(parseSkillSource("git@ghe.example.com:org/repo.git")?.suggestedName).toBe("repo");
  });

  it("stores an ssh clone url exactly as typed, so a forced .git suffix cannot break azure devops or codecommit", () => {
    for (const url of [
      "git@ghe.example.com:org/repo",
      "git@ssh.dev.azure.com:v3/org/project/repo",
      "ssh://git@ghe.example.com/org/repo",
      "ssh://apka1234@git-codecommit.us-east-1.amazonaws.com/v1/repos/my-repo",
      "ssh://git@ghe.example.com:2222/org/nested/repo.git",
    ]) {
      expect(parseSkillSource(url)?.parsed).toEqual({ source: "url", url });
      expect(parseSkillSource(url, "plugins/x", "release/v2")?.parsed).toMatchObject({ url, ref: "release/v2" });
    }
    expect(parseSkillSource("git@ssh.dev.azure.com:v3/org/project/repo")?.suggestedName).toBe("repo");
  });

  it("accepts an internal host whose last label is not alphabetic, matching the https rule", () => {
    expect(parseSkillSource("git@gitlab.internal.k8s2:org/repo.git")?.parsed).toEqual({
      source: "url",
      url: "git@gitlab.internal.k8s2:org/repo.git",
    });
    expect(parseSkillSource("https://gitlab.internal.k8s2/org/repo")?.parsed).toEqual({
      source: "url",
      url: "https://gitlab.internal.k8s2/org/repo",
    });
  });

  it("combines an ssh clone url with an explicit subfolder", () => {
    expect(parseSkillSource("git@ghe.example.com:org/repo.git", "plugins/my-skill")?.parsed).toEqual({
      source: "git-subdir",
      url: "git@ghe.example.com:org/repo.git",
      path: "plugins/my-skill",
    });
    expect(parseSkillSource("git@ghe.example.com:org/repo.git", "../etc")).toBeNull();
  });

  it("rejects ssh-looking input without a host or repo path", () => {
    expect(parseSkillSource("git@ghe.example.com:repo.git")).toBeNull();
    expect(parseSkillSource("git@localhost:org/repo.git")).toBeNull();
    expect(parseSkillSource("git@:org/repo.git")).toBeNull();
    expect(parseSkillSource("ssh://ghe.example.com/org/repo.git")).toBeNull();
  });

  it("rejects ssh remotes with ip hosts or traversal segments", () => {
    expect(parseSkillSource("git@10.0.0.5:org/repo.git")).toBeNull();
    expect(parseSkillSource("ssh://git@169.254.169.254/org/repo")).toBeNull();
    expect(parseSkillSource("git@ghe.example.com:../etc")).toBeNull();
    expect(parseSkillSource("ssh://git@ghe.example.com/org/../repo")).toBeNull();
    expect(parseSkillSource("git@ghe.example.com:org/../../etc/passwd")).toBeNull();
    expect(parseSkillSource("git@ghe.example.com:org/.github")?.parsed).toEqual({
      source: "url",
      url: "git@ghe.example.com:org/.github",
    });
  });

  it("rejects an ssh remote carrying a password, which would publish a secret on the feed", () => {
    expect(parseSkillSource("ssh://git:s3cret@ghe.example.com/org/repo.git")).toBeNull();
  });

  it("returns null for empty and garbage input", () => {
    expect(parseSkillSource("")).toBeNull();
    expect(parseSkillSource("   ")).toBeNull();
    expect(parseSkillSource("not a url")).toBeNull();
  });

  it("parses an S3 zip URL into an archive source and names the skill after the file", () => {
    expect(parseSkillSource("https://skills-bucket.s3.us-east-1.amazonaws.com/plugins/My_Skill-1.0.0.zip")).toEqual({
      parsed: { source: "archive", url: "https://skills-bucket.s3.us-east-1.amazonaws.com/plugins/My_Skill-1.0.0.zip" },
      label: "Zip archive — skills-bucket.s3.us-east-1.amazonaws.com/plugins/My_Skill-1.0.0.zip",
      suggestedName: "my-skill-1-0-0",
    });
  });

  it.each([
    "https://bucket.s3.amazonaws.com/skill.ZIP?versionId=abc",
    "https://www.gitlab.com:8443/team/repo/-/archive/release/repo.zip?download=1",
  ])("preserves the archive URL %s including its query string", (url) => {
    expect(parseSkillSource(url)?.parsed).toEqual({ source: "archive", url });
  });

  it("ignores the subfolder for a zip URL since the archive is installed whole", () => {
    expect(parseSkillSource("https://artifacts.example.com/skill.zip", "plugins/x")?.parsed).toEqual({
      source: "archive",
      url: "https://artifacts.example.com/skill.zip",
    });
  });

  it("rejects a plain http zip URL", () => {
    expect(parseSkillSource("http://artifacts.example.com/skill.zip")).toBeNull();
  });

  it("treats a github zip download URL as an archive rather than a repo path", () => {
    expect(parseSkillSource("https://github.com/org/repo/releases/download/v1/skill.zip")?.parsed).toEqual({
      source: "archive",
      url: "https://github.com/org/repo/releases/download/v1/skill.zip",
    });
  });

  it("suggests a kebab-friendly name from the last path segment", () => {
    expect(parseSkillSource("github.com/org/my-awesome-skill")?.suggestedName).toBe("my-awesome-skill");
    expect(parseSkillSource("github.com/org/repo/tree/main/plugins/cool-skill")?.suggestedName).toBe("cool-skill");
    expect(parseSkillSource("gitlab.com/org/repo", "plugins/x")?.suggestedName).toBe("x");
  });

  it("rejects a bad explicit subfolder for a github repo", () => {
    expect(parseSkillSource("github.com/org/repo", "../etc")).toBeNull();
    expect(parseSkillSource("github.com/org/repo", "/abs")).toBeNull();
    expect(parseSkillSource("github.com/org/repo", "a//b")).toBeNull();
  });

  it.each(["main", "a".repeat(40)])("treats a root blob at %s as the plain repo", (target) => {
    expect(parseSkillSource(`github.com/org/repo/blob/${target}/SKILL.md`)?.parsed).toEqual({
      source: "github",
      repo: "org/repo",
      ...(target === "main" ? { ref: target } : { sha: target }),
    });
  });

  it("strips query strings and fragments before parsing", () => {
    expect(parseSkillSource("github.com/org/repo?tab=readme")?.parsed).toEqual({ source: "github", repo: "org/repo" });
    expect(parseSkillSource("github.com/org/repo#section")?.parsed).toEqual({ source: "github", repo: "org/repo" });
  });

  it("rejects a tree URL whose folder has a space or percent-encoded segment", () => {
    expect(parseSkillSource("github.com/org/repo/tree/main/a b")).toBeNull();
    expect(parseSkillSource("github.com/org/repo/tree/main/a%20b")).toBeNull();
  });

  it("routes uppercase and www github hosts through the github shorthand", () => {
    expect(parseSkillSource("GitHub.com/org/repo/tree/main/x")?.parsed).toEqual({
      ...githubRefSource,
      path: "x",
    });
    expect(parseSkillSource("www.github.com/org/repo")?.parsed).toEqual({ source: "github", repo: "org/repo" });
  });

  it("keeps a dotted tree directory and removes a blob filename regardless of extension", () => {
    expect(parseSkillSource("github.com/org/repo/tree/main/my.md")?.parsed).toEqual({
      ...githubRefSource,
      path: "my.md",
    });
    expect(parseSkillSource("github.com/org/repo/blob/main/my.skill")?.parsed).toEqual({
      source: "github",
      repo: "org/repo",
      ref: "main",
    });
  });

  it.each([
    ["github.com/org/repo/tree/main", { source: "github", repo: "org/repo", ref: "main" }],
    ["gitlab.com/team/repo/-/tree/release", { source: "url", url: "https://gitlab.com/team/repo", ref: "release" }],
  ])("keeps the root repository and ref for %s", (url, source) => {
    expect(parseSkillSource(url)?.parsed).toEqual(source);
    const selected = { source: "git-subdir", ref: source.ref, path: "skills/review" };
    expect(parseSkillSource(url, selected.path)?.parsed).toMatchObject(selected);
  });

  it.each([
    ["gitlab.com", "tree/release/plugins/x", ""],
    ["WWW.GITLAB.COM:8443", "blob/release/plugins/x/SKILL.md", ":8443"],
    ["www.gitlab.com", "blob/release/plugins/x/example.zip", ""],
  ])("normalizes GitLab browser host %s and path %s", (host, route, port) => {
    const expected = {
      source: "git-subdir",
      url: `https://gitlab.com${port}/team/subgroup/repo`,
      path: "plugins/x",
      ref: "release",
    };
    const source = parseSkillSource(`https://${host}/team/subgroup/repo/-/${route}`);
    expect(source?.parsed).toEqual(expected);
    expect(source?.label).toContain("release");
  });

  it.each(["github.com/org/repo/tree", "gitlab.com/team/repo/-/tree"])(
    "preserves an encoded or explicitly selected slash-containing ref in %s",
    (prefix) => {
      const encoded = parseSkillSource(`https://${prefix}/release%2Fv2/plugins/x`);
      const explicit = parseSkillSource(`https://${prefix}/release/v2/plugins/x`, "", "release/v2");
      expect(encoded?.parsed).toEqual(explicit?.parsed);
      expect(explicit?.parsed).toMatchObject({ ref: "release/v2", path: "plugins/x" });
      expect(parseSkillSource(`https://${prefix}/release/v2/plugins/x`, "", "different")).toBeNull();
    },
  );

  it("normalizes commit pins for an explicit clone ref", () => {
    const sha = "abcdef1234".repeat(4);
    const fromInput = parseSkillSource("https://gitlab.com/team/repo", "plugins/x", sha.toUpperCase())?.parsed;
    expect(fromInput).toMatchObject({ sha });
    expect(fromInput).not.toHaveProperty("ref");
  });

  it("kebab-cases the suggested name from a mixed-case repo", () => {
    expect(parseSkillSource("github.com/Org/My_Repo")?.suggestedName).toBe("my-repo");
  });

  it("rejects a bare host or single-segment raw git url", () => {
    expect(parseSkillSource("gitlab.com")).toBeNull();
    expect(parseSkillSource("gitlab.com/org")).toBeNull();
  });
});

// Skill sources are served on the unauthenticated public feeds and cloned by clients, so the
// parser must never publish an insecure, credentialed, internal, or malformed clone URL.
describe("parseSkillSource — security boundary", () => {
  it("rejects schemes other than https and user-qualified ssh", () => {
    for (const url of [
      "http://gitlab.com/org/repo",
      "HTTP://gitlab.com/org/repo",
      "ssh://gitlab.com/org/repo",
      "git://gitlab.com/org/repo",
      "ftp://gitlab.com/org/repo",
      "file:///etc/passwd",
      "javascript:alert(1)",
      "data:text/plain,hi",
      "//gitlab.com/org/repo",
    ]) {
      expect(parseSkillSource(url)).toBeNull();
    }
  });

  it("rejects URLs with embedded credentials", () => {
    expect(parseSkillSource("https://user:token@gitlab.com/org/repo")).toBeNull();
    expect(parseSkillSource("https://user@gitlab.com/org/repo")).toBeNull();
    // userinfo confusion: the real host is evil.com, not github.com
    expect(parseSkillSource("https://github.com@evil.com/org/repo")).toBeNull();
  });

  it("rejects IP-literal hosts (loopback, private, metadata, obfuscated, IPv6)", () => {
    for (const url of [
      "https://127.0.0.1/org/repo",
      "https://10.0.0.5/org/repo",
      "https://169.254.169.254/org/repo",
      "https://2130706433/org/repo",
      "https://[::ffff:127.0.0.1]/org/repo",
    ]) {
      expect(parseSkillSource(url)).toBeNull();
    }
  });

  it("does not grant GitHub shorthand to a look-alike host", () => {
    expect(parseSkillSource("https://github.com.evil.com/org/repo")?.parsed).toEqual({
      source: "url",
      url: "https://github.com.evil.com/org/repo",
    });
  });

  it("rejects GitHub org/repo segments with illegal characters", () => {
    expect(parseSkillSource("github.com/o@x/repo")).toBeNull();
    expect(parseSkillSource("github.com/org/..%2f..%2fx")).toBeNull();
  });
});

describe("isValidSubPath", () => {
  it("accepts relative segment paths", () => {
    expect(isValidSubPath("plugins/x")).toBe(true);
    expect(isValidSubPath("sub/dir")).toBe(true);
    expect(isValidSubPath("a.b-c_d")).toBe(true);
    expect(isValidSubPath("plugins/x/")).toBe(true);
  });

  it("rejects empty, traversal, absolute, and double-slash paths", () => {
    expect(isValidSubPath("")).toBe(false);
    expect(isValidSubPath("../etc")).toBe(false);
    expect(isValidSubPath("/abs")).toBe(false);
    expect(isValidSubPath("a//b")).toBe(false);
  });
});
